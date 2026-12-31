//! The drafter's CUDA module: its GEMVs and context GEMMs from the shared templates, and its own
//! kernels. Entries start with `dflash_`, so they never collide with the target's (design D1).
//!
//! Rows are `[rows][width]` everywhere. The K/V cache is `[layers][ring][KV heads][head_dim]` with
//! position t in slot t mod ring. Kernels read positions from device memory, so one captured graph
//! serves every pass. BF16 rounding follows vLLM's served kernels (design D11).
//!
//! Only weights are `const T* __restrict__`: a load through such a parameter promises constant data, which the
//! kernel before may still be writing (`knowledge/playbooks/hyperconnection.md`; `tests/pdl_inputs.rs` holds the
//! target's kernels to the same rule).
use super::plan::{DrafterPlan, ATTN_KEY_TILE, ATTN_THREADS, TOPK_PER_THREAD, TOPK_THREADS};
use super::{MAX_BLOCK_ROWS, MAX_DRAFTS};
use crate::codegen::{fill, gemm_source, pdl_kernels, source_digest, staged_width_source, Generated, GemmOut, KernelEntry, PRELUDE, SILU_MUL};
use crate::plan::GemmTile;
use crate::target::Target;

pub const GEMV_ARGS: &[&str] = &["W", "x", "y"];
pub const GEMM_ARGS: &[&str] = &["A", "W", "C", "M"];
pub const TAP_ARGS: &[&str] = &["state", "taps", "tap"];
pub const CONTEXT_NORM_ARGS: &[&str] = &["x", "w", "y"];
pub const ROTARY_ARGS: &[&str] = &["start", "table"];
pub const CONTEXT_APPEND_ARGS: &[&str] = &["kv", "k_norms", "table", "start", "k_cache", "v_cache"];
pub const EMBED_ARGS: &[&str] = &["embedding", "anchor", "norm_w", "residual", "normed"];
pub const CONV_IN_ARGS: &[&str] = &["x", "deltas", "base", "y"];
pub const CONV_OUT_ARGS: &[&str] = &["x", "deltas", "base", "norm_w", "residual", "normed"];
pub const BLOCK_APPEND_ARGS: &[&str] = &["qkv", "q_norm", "k_norm", "table", "start", "k_cache", "v_cache"];
pub const ATTN_ARGS: &[&str] = &["qkv", "k_cache", "v_cache", "stats", "parts", "start"];
pub const ATTN_MERGE_ARGS: &[&str] = &["stats", "parts", "out"];
pub const SILU_ARGS: &[&str] = &["gate_up", "out"];
pub const TOPK_ARGS: &[&str] = &["logits", "parts"];
pub const TOPK_MERGE_ARGS: &[&str] = &["parts", "ids", "values"];
pub const SELECT_ARGS: &[&str] = &["ids", "values", "hidden", "predecessors", "successors", "anchor", "drafts", "confidence", "count"];

/// The GEMV of `linear` at `rows` rows.
pub fn gemv_entry(linear: &str, rows: u32) -> String { format!("dflash_gemv_{linear}_m{rows}") }

/// The prompt-context GEMM of `linear`.
pub fn gemm_entry(linear: &str) -> String { format!("gemm_dflash_{linear}") }

pub fn attn_entry(rows: u32) -> String { format!("dflash_attn_m{rows}") }

/// `src`, a kernel from a template the target's kernels share, with its input `param` an ordinary pointer:
/// the kernel before it in the pass writes that input (see the module's comment).
fn written_input(src: String, param: &str) -> String {
    let shared = format!("const bf16* __restrict__ {param},");
    assert_eq!(src.matches(&shared).count(), 1, "one input {param}");
    src.replace(&shared, &format!("const bf16* {param},"))
}

const HELPERS: &str = r#"
namespace dflash_ns {
constexpr int H = @H@, HV = H / 8, LAYERS = @LAYERS@, HEADS = @HEADS@, KVH = @KVH@, HD = 128, GROUP = HEADS / KVH;
constexpr int RING = @RING@, WINDOW = @WINDOW@, QKV = (HEADS + 2 * KVH) * HD, KV = KVH * HD;
constexpr int CONV_GROUPS = @CONV_GROUPS@, CONV_GROUP = H / CONV_GROUPS;
constexpr int MAX_POS = @MAX_POS@;
constexpr int VOCAB = @VOCAB@;
constexpr float EPS = @EPS@f;
static_assert(H % 256 == 0 && HV <= 1024 && CONV_GROUP % 8 == 0, "one thread per 8 channels, in whole warps");
static_assert(HEADS % 8 == 0 && KVH % 8 == 0, "the append kernels take 8 heads a block");
}
// Whether `rows` rows from position `start` are ones the model has. The kernels that index the cache check the
// position they read: a replayed graph has no host check, and a slot is the position modulo RING.
__device__ __forceinline__ bool has_positions(int start, int rows) { return start >= 0 && start <= dflash_ns::MAX_POS - rows; }
// Whether the anchor read from the device has a row in the token tables. One that has none counts as a row of zeros, so
// the drafts mean nothing but are still tokens.
__device__ __forceinline__ bool has_token(int token) { return token >= 0 && token < dflash_ns::VOCAB; }
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 rn(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 r; bf16* o = reinterpret_cast<bf16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = rn(f[j]);
  return r;
}
// 1 / sqrt(mean(x^2) + eps) over a block of H / 8 threads holding 8 channels each. Every thread calls it.
__device__ __forceinline__ float row_inverse_rms(const float* x, float* red) {
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    const float t = warp_sum(threadIdx.x < dflash_ns::HV / 32 ? red[threadIdx.x] : 0.f);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  return rsqrtf(red[0] / dflash_ns::H + dflash_ns::EPS);
}
// One head of 128, held by 8 threads: thread j owns channels 8j.. and 64 + 8j.., which rotate together.
// Normalized and rotated by the row of the rotary table at `table`, each step rounded once.
__device__ __forceinline__ void norm_rotate(const uint4* head, const uint4* w, const uint4* table, int j, uint4* out) {
  float a[8], b[8], wa[8], wb[8], c[8], s[8];
  unpack8(head[j], a); unpack8(head[j + 8], b); unpack8(w[j], wa); unpack8(w[j + 8], wb);
  unpack8(table[j], c); unpack8(table[j + 8], s);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += a[i] * a[i] + b[i] * b[i];
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss / 128 + dflash_ns::EPS);
  float x[8], y[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float n0 = bf(rn(a[i] * inv * wa[i])), n1 = bf(rn(b[i] * inv * wb[i]));
    x[i] = n0 * c[i] - n1 * s[i]; y[i] = n1 * c[i] + n0 * s[i];
  }
  out[0] = pack8(x); out[1] = pack8(y);
}
// 8 channels of a two-tap convolution: coefficient, product and sum are each rounded, as the reference
// does. x is row `row`'s input, `side` the deltas' and base's first index.
__device__ __forceinline__ void convolve8(const bf16* x, const bf16* deltas, const bf16* base, int side, int row, float* y) {
  using namespace dflash_ns;
  const int v = threadIdx.x;
  float x0[8], x1[8], b0[8], b1[8];
  unpack8(reinterpret_cast<const uint4*>(x)[(size_t)row * HV + v], x0);
  if (row > 0) unpack8(reinterpret_cast<const uint4*>(x)[(size_t)(row - 1) * HV + v], x1);
  const uint4* b = reinterpret_cast<const uint4*>(base) + side * 2 * HV;
  unpack8(b[v], b0); unpack8(b[HV + v], b1);
  const bf16* d = deltas + ((size_t)row * 4 + side * 2) * CONV_GROUPS + v / (CONV_GROUP / 8);
  const float d0 = bf(d[0]), d1 = bf(d[CONV_GROUPS]);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t0 = bf(rn(bf(rn(b0[j] + d0)) * x0[j]));
    const float t1 = row > 0 ? bf(rn(bf(rn(b1[j] + d1)) * x1[j])) : 0.f;
    y[j] = bf(rn(t0 + t1));
  }
}
"#;

const CONTEXT: &str = r#"
// Mean over the target's @STREAMS@ residual streams [rows][streams][H], into tap `tap` of [rows][taps][H]:
// row blockIdx.x of the grid.
extern "C" __global__ void __launch_bounds__(dflash_ns::HV)
dflash_tap(const bf16* state, bf16* __restrict__ taps, int tap) {
  using namespace dflash_ns;
  pdl_entry();
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < @STREAMS@; ++s) {
    float f[8]; unpack8(reinterpret_cast<const uint4*>(state)[((size_t)blockIdx.x * @STREAMS@ + s) * HV + threadIdx.x], f);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] += f[j];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) sum[j] *= 1.f / @STREAMS@;
  reinterpret_cast<uint4*>(taps)[((size_t)blockIdx.x * @TAPS@ + tap) * HV + threadIdx.x] = pack8(sum);
}
// RMSNorm of the projected taps, row blockIdx.x.
extern "C" __global__ void __launch_bounds__(dflash_ns::HV)
dflash_context_norm(const bf16* x, const bf16* __restrict__ w, bf16* __restrict__ y) {
  using namespace dflash_ns;
  pdl_entry();
  __shared__ float red[32];
  float f[8], wf[8];
  unpack8(reinterpret_cast<const uint4*>(x)[(size_t)blockIdx.x * HV + threadIdx.x], f);
  const float inv = row_inverse_rms(f, red);
  unpack8(reinterpret_cast<const uint4*>(w)[threadIdx.x], wf);
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = f[j] * inv * wf[j];
  reinterpret_cast<uint4*>(y)[(size_t)blockIdx.x * HV + threadIdx.x] = pack8(f);
}
namespace dflash_rotary_ns {
// 1 / theta^(2i / 128), computed on the host in f32 as the reference does.
__constant__ float INV_FREQ[64] = {@INV_FREQ@};
}
// The 64 cosines then the 64 sines of position *start + blockIdx.x, in BF16. The angle is formed in f32;
// the FP64 sincos is exact under fast math, and runs once a pass rather than once a layer.
extern "C" __global__ void __launch_bounds__(64)
dflash_rotary(const int* start, bf16* __restrict__ table) {
  pdl_entry();
  double s, c; sincos((double)((float)(*start + (int)blockIdx.x) * dflash_rotary_ns::INV_FREQ[threadIdx.x]), &s, &c);
  bf16* row = table + (size_t)blockIdx.x * 128;
  row[threadIdx.x] = rn((float)c); row[64 + threadIdx.x] = rn((float)s);
}
// Context K and V [rows][layers][K heads, V heads][128] into the ring: grid (KVH / 8 * layers, rows). Rows past the
// last position, or before 0, leave the cache as it is.
extern "C" __global__ void __launch_bounds__(64)
dflash_context_append(const bf16* kv, const bf16* __restrict__ k_norms, const bf16* table,
                      const int* start, bf16* __restrict__ k_cache, bf16* __restrict__ v_cache) {
  using namespace dflash_ns;
  pdl_entry();
  if (!has_positions(*start, gridDim.y)) return;
  const int row = blockIdx.y, layer = blockIdx.x / (KVH / 8), head = blockIdx.x % (KVH / 8) * 8 + (threadIdx.x >> 3), j = threadIdx.x & 7;
  const uint4* k = reinterpret_cast<const uint4*>(kv + ((size_t)row * LAYERS + layer) * 2 * KV + head * HD);
  const uint4* v = k + KV / 8;
  const size_t at = (((size_t)layer * RING + (*start + row) % RING) * KVH + head) * (HD / 8) + j;
  uint4 out[2];
  norm_rotate(k, reinterpret_cast<const uint4*>(k_norms + layer * HD), reinterpret_cast<const uint4*>(table + (size_t)row * 128), j, out);
  reinterpret_cast<uint4*>(k_cache)[at] = out[0]; reinterpret_cast<uint4*>(k_cache)[at + 8] = out[1];
  reinterpret_cast<uint4*>(v_cache)[at] = v[j]; reinterpret_cast<uint4*>(v_cache)[at + 8] = v[j + 8];
}
"#;

const BLOCK: &str = r#"
// The block's embeddings and their first norm: row 0 is the anchor token, the others the mask token.
extern "C" __global__ void __launch_bounds__(dflash_ns::HV)
dflash_embed(const bf16* __restrict__ embedding, const int* anchor, const bf16* __restrict__ norm_w,
             bf16* __restrict__ residual, bf16* __restrict__ normed) {
  using namespace dflash_ns;
  pdl_entry();
  __shared__ float red[32];
  const int token = blockIdx.x == 0 ? *anchor : @MASK@;
  uint4 e = make_uint4(0, 0, 0, 0);
  if (has_token(token)) e = reinterpret_cast<const uint4*>(embedding)[(size_t)token * HV + threadIdx.x];
  const size_t at = (size_t)blockIdx.x * HV + threadIdx.x;
  reinterpret_cast<uint4*>(residual)[at] = e;
  float f[8], wf[8]; unpack8(e, f);
  const float inv = row_inverse_rms(f, red);
  unpack8(reinterpret_cast<const uint4*>(norm_w)[threadIdx.x], wf);
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = f[j] * inv * wf[j];
  reinterpret_cast<uint4*>(normed)[at] = pack8(f);
}
// The convolution before attention or the MLP, row blockIdx.x.
extern "C" __global__ void __launch_bounds__(dflash_ns::HV)
dflash_conv_in(const bf16* x, const bf16* deltas, const bf16* __restrict__ base, bf16* __restrict__ y) {
  pdl_entry();
  float f[8]; convolve8(x, deltas, base, 0, blockIdx.x, f);
  reinterpret_cast<uint4*>(y)[(size_t)blockIdx.x * dflash_ns::HV + threadIdx.x] = pack8(f);
}
// The convolution after attention or the MLP, added to the residual in place, and the next norm of the sum.
extern "C" __global__ void __launch_bounds__(dflash_ns::HV)
dflash_conv_out(const bf16* x, const bf16* deltas, const bf16* __restrict__ base,
                const bf16* __restrict__ norm_w, bf16* residual, bf16* __restrict__ normed) {
  using namespace dflash_ns;
  pdl_entry();
  __shared__ float red[32];
  const size_t at = (size_t)blockIdx.x * HV + threadIdx.x;
  float f[8], r[8], wf[8]; convolve8(x, deltas, base, 1, blockIdx.x, f);
  unpack8(reinterpret_cast<const uint4*>(residual)[at], r);
#pragma unroll
  for (int j = 0; j < 8; ++j) r[j] = bf(rn(r[j] + f[j]));
  reinterpret_cast<uint4*>(residual)[at] = pack8(r);
  const float inv = row_inverse_rms(r, red);
  unpack8(reinterpret_cast<const uint4*>(norm_w)[threadIdx.x], wf);
#pragma unroll
  for (int j = 0; j < 8; ++j) r[j] = r[j] * inv * wf[j];
  reinterpret_cast<uint4*>(normed)[at] = pack8(r);
}
// Normalizes and rotates a layer's query heads in place, and its key heads into the ring with their values:
// grid ((HEADS + KVH) / 8, rows), row y at position *start + y. A block outside the model's positions writes nothing.
extern "C" __global__ void __launch_bounds__(64)
dflash_block_append(bf16* qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm, const bf16* table,
                    const int* start, bf16* __restrict__ k_cache, bf16* __restrict__ v_cache) {
  using namespace dflash_ns;
  pdl_entry();
  if (!has_positions(*start, gridDim.y)) return;
  const int row = blockIdx.y, head = blockIdx.x * 8 + (threadIdx.x >> 3), j = threadIdx.x & 7;
  uint4* x = reinterpret_cast<uint4*>(qkv + (size_t)row * QKV + head * HD);
  const bool key = head >= HEADS;
  uint4 out[2];
  norm_rotate(x, reinterpret_cast<const uint4*>(key ? k_norm : q_norm), reinterpret_cast<const uint4*>(table + (size_t)row * 128), j, out);
  if (!key) { x[j] = out[0]; x[j + 8] = out[1]; return; }
  const size_t at = ((size_t)((*start + row) % RING) * KVH + head - HEADS) * (HD / 8) + j;
  reinterpret_cast<uint4*>(k_cache)[at] = out[0]; reinterpret_cast<uint4*>(k_cache)[at + 8] = out[1];
  const uint4* v = x + KV / 8;
  reinterpret_cast<uint4*>(v_cache)[at] = v[j]; reinterpret_cast<uint4*>(v_cache)[at + 8] = v[j + 8];
}
"#;

const ATTN_SHAPE: &str = r#"
namespace dflash_attn_ns {
constexpr int SPLITS = @SPLITS@, TILE = @TILE@, MAX_Q = dflash_ns::GROUP * @MAX_ROWS@;
constexpr float LOWEST = -1e30f, SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
// c += A B^T over 16 of the summed index: c holds rows r and r + 8 (r = lane / 4), columns 2 (lane % 4) and the next.
__device__ __forceinline__ void mma16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
}
"#;

/// Follows the structure of vLLM's `dflash_attn.cu` (Apache-2.0, "Copyright contributors to the vLLM
/// project"): a block per (KV head, split) reads its keys and values once for every query row, and a
/// second kernel merges the splits. The tile, thread and split counts are re-derived for GB10 (D6).
const ATTN: &str = r#"
// Block attention over [max(0, P + 1 - WINDOW), P + @ROWS@): block (KV head, split). Row r of the block sees
// the keys at positions >= P + r + 1 - WINDOW, later rows of the block included.
extern "C" __global__ void __launch_bounds__(@THREADS@, @CTAS@)
@ENTRY@(const bf16* qkv, const bf16* k_cache, const bf16* v_cache,
        float* __restrict__ stats, float* __restrict__ parts, const int* start) {
  using namespace dflash_ns;
  using namespace dflash_attn_ns;
  constexpr int ROWS = @ROWS@, Q = GROUP * ROWS;
  pdl_entry();
  if (!has_positions(*start, ROWS)) return;
  __shared__ __align__(16) bf16 qs[Q][HD];
  __shared__ __align__(16) bf16 vs[TILE][HD];
  __shared__ __align__(16) float sc[TILE][Q];  // a tile's scores, then their softmax weights
  __shared__ float m[Q], decay[Q];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kvh = blockIdx.x, split = blockIdx.y;
  for (int i = tid; i < Q * (HD / 8); i += @THREADS@) {
    const int g = i / (HD / 8), v = i % (HD / 8);
    reinterpret_cast<uint4*>(qs[g])[v] = reinterpret_cast<const uint4*>(qkv + (size_t)(g / GROUP) * QKV + (kvh * GROUP + g % GROUP) * HD)[v];
  }
  if (tid < Q) m[tid] = LOWEST;
  const int anchor = *start, first = max(0, anchor + 1 - WINDOW), end = anchor + ROWS;
  const int chunk = (end - first + SPLITS - 1) / SPLITS, t0 = first + split * chunk, t1 = min(end, t0 + chunk);
  const int shared = anchor + ROWS - WINDOW;  // the first position that every row sees
  float acc[Q], l = 0.f;  // l: the summed weights of query row tid, held here so that three blocks fit an SM
#pragma unroll
  for (int g = 0; g < Q; ++g) acc[g] = 0.f;
  __syncthreads();
#pragma unroll 1
  for (int base = t0; base < t1; base += TILE) {
    // Two threads a key, 64 channels each.
    {
      const int t = base + (tid >> 1), half = tid & 1;
      float s[Q];
#pragma unroll
      for (int g = 0; g < Q; ++g) s[g] = 0.f;
      if (t < t1) {
        const uint4* key = reinterpret_cast<const uint4*>(k_cache + ((size_t)(t % RING) * KVH + kvh) * HD + half * 64);
        uint4 kr[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) kr[v] = key[v];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          float kf[8]; unpack8(kr[v], kf);
#pragma unroll
          for (int g = 0; g < Q; ++g) {
            float qf[8]; unpack8(reinterpret_cast<const uint4*>(qs[g])[half * 8 + v], qf);
#pragma unroll
            for (int j = 0; j < 8; ++j) s[g] += kf[j] * qf[j];
          }
        }
      }
#pragma unroll
      for (int g = 0; g < Q; ++g) {
        s[g] += __shfl_xor_sync(0xffffffffu, s[g], 1);
        if (half == 0) sc[tid >> 1][g] = s[g] * SCALE;
      }
      for (int i = tid; i < TILE * (HD / 8); i += @THREADS@) {
        const int key_at = i / (HD / 8), v = i % (HD / 8), t = base + key_at;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (t < t1 && t >= shared) x = reinterpret_cast<const uint4*>(v_cache + ((size_t)(t % RING) * KVH + kvh) * HD)[v];
        reinterpret_cast<uint4*>(vs[key_at])[v] = x;
      }
    }
    __syncthreads();
    // A warp per query row: the running maximum, and the tile's weights relative to it. Masks come from the
    // positions, so a NaN key a row sees still reaches its output.
    for (int g = warp; g < Q; g += @THREADS@ / 32) {
      const int low = anchor + g / GROUP + 1 - WINDOW;
      float s[TILE / 32], mx = LOWEST; bool see[TILE / 32];
#pragma unroll
      for (int i = 0; i < TILE / 32; ++i) {
        const int k = lane * (TILE / 32) + i, t = base + k;
        see[i] = t < t1 && t >= low;
        s[i] = sc[k][g];
        if (see[i]) mx = fmaxf(mx, s[i]);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float now = fmaxf(m[g], mx), c = __expf(m[g] - now);
#pragma unroll
      for (int i = 0; i < TILE / 32; ++i) {
        sc[lane * (TILE / 32) + i][g] = see[i] ? __expf(s[i] - now) : 0.f;
      }
      // Every lane reads m[g] before the first of them writes it.
      __syncwarp();
      if (lane == 0) { decay[g] = c; m[g] = now; }
    }
    __syncthreads();
    // A thread per channel: the weighted sum of the values.
#pragma unroll
    for (int g = 0; g < Q; ++g) acc[g] *= decay[g];
    if (tid < Q) {
      l *= decay[tid];
#pragma unroll 8
      for (int k = 0; k < TILE; ++k) l += sc[k][tid];
    }
#pragma unroll 8
    for (int k = 0; k < TILE; ++k) {
      const float v = bf(vs[k][tid]);
#pragma unroll
      for (int g = 0; g < Q; g += 4) {
        const float4 p = *reinterpret_cast<const float4*>(&sc[k][g]);
        acc[g] += p.x * v; acc[g + 1] += p.y * v; acc[g + 2] += p.z * v; acc[g + 3] += p.w * v;
      }
    }
    // The positions before `shared`, at most ROWS - 1, were zeros above: a weight of 0 does not clear a NaN value, so
    // each is added only to the rows that see it.
#pragma unroll 1
    for (int t = base; t < min(t1, shared); ++t) {
      const float v = bf(v_cache[((size_t)(t % RING) * KVH + kvh) * HD + tid]);
#pragma unroll
      for (int g = 0; g < Q; ++g) if (t >= anchor + g / GROUP + 1 - WINDOW) acc[g] += sc[t - base][g] * v;
    }
    __syncthreads();
  }
  const size_t at = ((size_t)kvh * SPLITS + split) * MAX_Q;
#pragma unroll
  for (int g = 0; g < Q; ++g) parts[(at + g) * HD + tid] = acc[g];
  if (tid < Q) { stats[(at + tid) * 2] = m[tid]; stats[(at + tid) * 2 + 1] = l; }
}
"#;

/// [`ATTN`] on the tensor cores: the same tiles, masks and split outputs, with the scores and the weighted
/// sums on `mma.sync m16n8k16`. The weights are rounded to BF16 for the second product, and their sum
/// counts the rounded values. A product over channels or keys does not depend on their order, so each lane
/// takes 4 neighbouring ones a step and its 16-byte loads need no exchange between lanes.
const ATTN_MMA: &str = r#"
// Block attention over [max(0, P + 1 - WINDOW), P + @ROWS@): block (KV head, split). Row r of the block sees
// the keys at positions >= P + r + 1 - WINDOW, later rows of the block included.
extern "C" __global__ void __launch_bounds__(@THREADS@, @CTAS@)
@ENTRY@(const bf16* qkv, const bf16* k_cache, const bf16* v_cache,
        float* __restrict__ stats, float* __restrict__ parts, const int* start) {
  using namespace dflash_ns;
  using namespace dflash_attn_ns;
  constexpr int ROWS = @ROWS@, Q = GROUP * ROWS, NB = (Q + 7) / 8, MB = (Q + 15) / 16;
  static_assert(TILE == 64 && @THREADS@ == 128 && HD == 128, "a warp takes 16 keys and 32 channels");
  pdl_entry();
  if (!has_positions(*start, ROWS)) return;
  __shared__ __align__(16) bf16 qs[NB * 8][HD];  // rows Q and up are never read back
  __shared__ __align__(16) bf16 vs[TILE][HD];
  __shared__ __align__(16) float sc[MB * 16][TILE];  // a query row's scores, then its BF16 weights in the first half
  __shared__ float m[MB * 16], decay[MB * 16];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kvh = blockIdx.x, split = blockIdx.y;
  const int g8 = lane >> 2, q4 = lane & 3;  // the lane's row or column of 8, and its quarter of a product's 16
  for (int i = tid; i < Q * (HD / 8); i += @THREADS@) {
    const int g = i / (HD / 8), v = i % (HD / 8);
    reinterpret_cast<uint4*>(qs[g])[v] = reinterpret_cast<const uint4*>(qkv + (size_t)(g / GROUP) * QKV + (kvh * GROUP + g % GROUP) * HD)[v];
  }
  if (tid < Q) m[tid] = LOWEST;
  const int anchor = *start, first = max(0, anchor + 1 - WINDOW), end = anchor + ROWS;
  const int chunk = (end - first + SPLITS - 1) / SPLITS, t0 = first + split * chunk, t1 = min(end, t0 + chunk);
  const int shared = anchor + ROWS - WINDOW;  // the first position that every row sees
  float acc[MB][4][4], l = 0.f;  // l: the summed weights of query row lane * 4 + warp
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[b][j][e] = 0.f;
  __syncthreads();
#pragma unroll 1
  for (int base = t0; base < t1; base += TILE) {
    // A warp scores 16 keys. A lane holds 32 channels of two of them.
    {
      unsigned key[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t = base + warp * 16 + g8 + h * 8;
        const uint4* p = reinterpret_cast<const uint4*>(k_cache + ((size_t)(t % RING) * KVH + kvh) * HD + q4 * 32);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint4 x = t < t1 ? p[v] : make_uint4(0, 0, 0, 0);
          key[h][v * 4] = x.x; key[h][v * 4 + 1] = x.y; key[h][v * 4 + 2] = x.z; key[h][v * 4 + 3] = x.w;
        }
      }
      for (int i = tid; i < TILE * (HD / 8); i += @THREADS@) {
        const int key_at = i / (HD / 8), v = i % (HD / 8), t = base + key_at;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (t < t1 && t >= shared) x = reinterpret_cast<const uint4*>(v_cache + ((size_t)(t % RING) * KVH + kvh) * HD)[v];
        reinterpret_cast<uint4*>(vs[key_at])[v] = x;
      }
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const uint2* q = reinterpret_cast<const uint2*>(&qs[b * 8 + g8][q4 * 32]);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const uint2 y = q[s];
          mma16(c, key[0][2 * s], key[1][2 * s], key[0][2 * s + 1], key[1][2 * s + 1], y.x, y.y);
        }
        const int k = warp * 16 + g8, g = b * 8 + q4 * 2;
        sc[g][k] = c[0] * SCALE; sc[g + 1][k] = c[1] * SCALE; sc[g][k + 8] = c[2] * SCALE; sc[g + 1][k + 8] = c[3] * SCALE;
      }
    }
    __syncthreads();
    // A warp per query row: the running maximum, and the tile's weights relative to it. Masks come from the
    // positions, so a NaN key a row sees still reaches its output.
    for (int g = warp; g < Q; g += 4) {
      const int low = anchor + g / GROUP + 1 - WINDOW;
      float s[2], mx = LOWEST, sum = 0.f; bool see[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int k = lane * 2 + i, t = base + k;
        see[i] = t < t1 && t >= low;
        s[i] = sc[g][k];
        if (see[i]) mx = fmaxf(mx, s[i]);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float now = fmaxf(m[g], mx), c = __expf(m[g] - now);
      // Every lane reads the row's scores and m[g] before any lane writes over them.
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const bf16 w = rn(see[i] ? __expf(s[i] - now) : 0.f);
        reinterpret_cast<bf16*>(sc[g])[lane * 2 + i] = w;
        sum += bf(w);
      }
      sum = warp_sum(sum);
      if (lane == g / 4) l = l * c + sum;
      if (lane == 0) { decay[g] = c; m[g] = now; }
    }
    __syncthreads();
    // A warp sums 32 channels for every query row. A lane holds 4 channels of 4 keys a step.
#pragma unroll
    for (int b = 0; b < MB; ++b) {
      const float d0 = decay[b * 16 + g8], d1 = decay[b * 16 + g8 + 8];
#pragma unroll
      for (int j = 0; j < 4; ++j) { acc[b][j][0] *= d0; acc[b][j][1] *= d0; acc[b][j][2] *= d1; acc[b][j][3] *= d1; }
    }
#pragma unroll
    for (int s = 0; s < TILE / 16; ++s) {
      const int k = s * 16 + q4 * 4;
      uint2 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const uint2*>(&vs[k + i][warp * 32 + g8 * 4]);
      const unsigned lo[4] = {__byte_perm(v[0].x, v[1].x, 0x5410), __byte_perm(v[0].x, v[1].x, 0x7632), __byte_perm(v[0].y, v[1].y, 0x5410), __byte_perm(v[0].y, v[1].y, 0x7632)};
      const unsigned hi[4] = {__byte_perm(v[2].x, v[3].x, 0x5410), __byte_perm(v[2].x, v[3].x, 0x7632), __byte_perm(v[2].y, v[3].y, 0x5410), __byte_perm(v[2].y, v[3].y, 0x7632)};
#pragma unroll
      for (int b = 0; b < MB; ++b) {
        const uint2 a = *reinterpret_cast<const uint2*>(reinterpret_cast<const bf16*>(sc[b * 16 + g8]) + k);
        const uint2 z = *reinterpret_cast<const uint2*>(reinterpret_cast<const bf16*>(sc[b * 16 + g8 + 8]) + k);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma16(acc[b][j], a.x, z.x, a.y, z.y, lo[j], hi[j]);
      }
    }
    // The positions before `shared`, at most ROWS - 1, were zeros above: a weight of 0 does not clear a NaN value, so
    // each is added only to the rows that see it.
#pragma unroll 1
    for (int t = base; t < min(t1, shared); ++t) {
      const bf16* v = v_cache + ((size_t)(t % RING) * KVH + kvh) * HD + warp * 32 + q4 * 8;
#pragma unroll
      for (int b = 0; b < MB; ++b)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int g = b * 16 + g8 + (e >> 1) * 8;
          if (g >= Q || t < anchor + g / GROUP + 1 - WINDOW) continue;
          const float w = bf(reinterpret_cast<const bf16*>(sc[g])[t - base]);
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[b][j][e] += w * bf(v[(e & 1) * 4 + j]);
        }
    }
    __syncthreads();
  }
  const size_t at = ((size_t)kvh * SPLITS + split) * MAX_Q;
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int g = b * 16 + g8 + (e >> 1) * 8;
      if (g < Q)
#pragma unroll
        for (int j = 0; j < 4; ++j) parts[(at + g) * HD + warp * 32 + (q4 * 2 + (e & 1)) * 4 + j] = acc[b][j][e];
    }
  const int mine = lane * 4 + warp;
  if (mine < Q) { stats[(at + mine) * 2] = m[mine]; stats[(at + mine) * 2 + 1] = l; }
}
"#;

const ATTN_MERGE: &str = r#"
// Merges the splits: grid (HEADS, rows), a thread per channel.
extern "C" __global__ void __launch_bounds__(dflash_ns::HD)
dflash_attn_merge(const float* stats, const float* parts, bf16* __restrict__ out) {
  using namespace dflash_ns;
  using namespace dflash_attn_ns;
  pdl_entry();
  const int g = blockIdx.y * GROUP + blockIdx.x % GROUP;
  const size_t at = (size_t)(blockIdx.x / GROUP) * SPLITS;
  float ms[SPLITS], top = LOWEST;
#pragma unroll
  for (int s = 0; s < SPLITS; ++s) { ms[s] = stats[((at + s) * MAX_Q + g) * 2]; top = fmaxf(top, ms[s]); }
  float L = 0.f, O = 0.f;
#pragma unroll
  for (int s = 0; s < SPLITS; ++s) {
    const float e = __expf(ms[s] - top);
    L += stats[((at + s) * MAX_Q + g) * 2 + 1] * e;
    O += parts[((at + s) * MAX_Q + g) * HD + threadIdx.x] * e;
  }
  out[((size_t)blockIdx.y * HEADS + blockIdx.x) * HD + threadIdx.x] = rn(O / L);
}
"#;

const TOPK: &str = r#"
namespace dflash_topk_ns {
constexpr int VOCAB = @VOCAB@, K = @K@, THREADS = @THREADS@, PER_THREAD = @PER_THREAD@, SLICE = THREADS * PER_THREAD;
constexpr int SLICES = (VOCAB + SLICE - 1) / SLICE, MERGE = (SLICES * K + THREADS - 1) / THREADS;
static_assert(VOCAB % SLICE == 0 || VOCAB % SLICE >= K, "the last slice holds fewer tokens than the candidates");
static_assert(SLICE <= 4096, "a slice's token takes 12 bits");
// Unsigned order of BF16 values: -0 is 0, and NaN is below everything.
__device__ __forceinline__ unsigned order(unsigned b) {
  if ((b & 0x7fffu) > 0x7f80u) return 0u;
  if (b == 0x8000u) b = 0u;
  return (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
}
__device__ __forceinline__ unsigned value_bits(unsigned o) {
  return o == 0u ? 0x7fc0u : (o & 0x8000u) ? (o & 0x7fffu) : (~o & 0xffffu);
}
__device__ __forceinline__ unsigned long long warp_max(unsigned long long v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { const unsigned long long u = __shfl_xor_sync(0xffffffffu, v, o); if (u > v) v = u; }
  return v;
}
__device__ __forceinline__ unsigned warp_max(unsigned v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// The K largest of the block's keys, one a round: every key differs, so each round takes the largest below
// the last one. 0 is no key. Every thread returns with all K in `best`.
template <typename Key, int N> __device__ __forceinline__ void largest(const Key* keys, Key* red, Key* best) {
  Key last = ~(Key)0;
#pragma unroll 1
  for (int r = 0; r < K; ++r) {
    Key mine = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) if (keys[i] < last && keys[i] > mine) mine = keys[i];
    mine = warp_max(mine);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mine;
    __syncthreads();
    last = 0;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) if (red[w] > last) last = red[w];
    if (threadIdx.x == 0) best[r] = last;
    __syncthreads();
  }
}
}
// The K best logits of a vocabulary slice: grid (slices, rows). A key is the logit's order above the token's
// distance from the slice's end, so equal logits rank by lowest token.
extern "C" __global__ void __launch_bounds__(dflash_topk_ns::THREADS)
dflash_topk(const bf16* logits, unsigned long long* __restrict__ parts) {
  using namespace dflash_topk_ns;
  pdl_entry();
  __shared__ unsigned red[THREADS / 32], best[K];
  const int first = blockIdx.x * SLICE;
  const unsigned short* row = reinterpret_cast<const unsigned short*>(logits) + (size_t)blockIdx.y * VOCAB + first;
  unsigned keys[PER_THREAD];
#pragma unroll
  for (int i = 0; i < PER_THREAD; ++i) {
    const int t = threadIdx.x * PER_THREAD + i;
    keys[i] = first + t < VOCAB ? ((order(row[t]) << 12) | (unsigned)(SLICE - 1 - t)) + 1u : 0u;
  }
  largest<unsigned, PER_THREAD>(keys, red, best);
  if (threadIdx.x < K) {
    const unsigned key = best[threadIdx.x] - 1u, token = first + SLICE - 1 - (key & 0xfffu);
    parts[((size_t)blockIdx.y * SLICES + blockIdx.x) * K + threadIdx.x] = ((unsigned long long)(key >> 12) << 32) | (0xffffffffu - token);
  }
}
// The K best of the slices' candidates, highest first: grid (rows).
extern "C" __global__ void __launch_bounds__(dflash_topk_ns::THREADS)
dflash_topk_merge(const unsigned long long* parts, int* __restrict__ ids, float* __restrict__ values) {
  using namespace dflash_topk_ns;
  pdl_entry();
  __shared__ unsigned long long red[THREADS / 32], best[K];
  unsigned long long keys[MERGE];
#pragma unroll
  for (int i = 0; i < MERGE; ++i) {
    const int c = threadIdx.x + i * THREADS;
    keys[i] = c < SLICES * K ? parts[(size_t)blockIdx.x * SLICES * K + c] : 0ull;
  }
  largest<unsigned long long, MERGE>(keys, red, best);
  if (threadIdx.x < K) {
    const unsigned long long key = best[threadIdx.x];
    const unsigned short bits = (unsigned short)value_bits((unsigned)(key >> 32));
    ids[blockIdx.x * K + threadIdx.x] = (int)(0xffffffffu - (unsigned)key);
    values[blockIdx.x * K + threadIdx.x] = bf(*reinterpret_cast<const bf16*>(&bits));
  }
}
"#;

const SELECT: &str = r#"
namespace dflash_select_ns {
constexpr int K = @K@, RANK = @RANK@, LANES = 32, ITERS = (RANK / 8 + LANES - 1) / LANES, MAX_DRAFTS = @MAX_DRAFTS@;
}
// The greedy path of `count` drafts, one block with a warp per candidate. Candidate b after token a scores its
// logit plus the sum over the rank of predecessors[a] hidden successors[b]; equal scores go to the lowest token.
// A draft's confidence is the logit of its softmax share: its score less the log of the other candidates' summed exponentials.
extern "C" __global__ void __launch_bounds__(dflash_select_ns::K * 32)
dflash_select(const int* ids, const float* values, const bf16* hidden,
              const bf16* __restrict__ predecessors, const bf16* __restrict__ successors, const int* anchor,
              int* __restrict__ drafts, float* __restrict__ confidence, int count) {
  using namespace dflash_select_ns;
  pdl_entry();
  __shared__ float score[K];
  const int cand = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int before = *anchor;
  bool known = has_token(before);  // the drafts after it are candidates, which all are tokens
#pragma unroll 1
  for (int d = 0; d < count; ++d) {
    const int token = ids[d * K + cand];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < ITERS; ++i) {
      const int v = i * LANES + lane;
      if (v < RANK / 8) {
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, h[8], b[8];
        if (known) unpack8(reinterpret_cast<const uint4*>(predecessors + (size_t)before * RANK)[v], a);
        unpack8(reinterpret_cast<const uint4*>(hidden + (size_t)d * RANK)[v], h);
        unpack8(reinterpret_cast<const uint4*>(successors + (size_t)token * RANK)[v], b);
#pragma unroll
        for (int j = 0; j < 8; ++j) s += a[j] * h[j] * b[j];
      }
    }
    s = warp_sum(s);
    if (lane == 0) score[cand] = values[d * K + cand] + s;
    __syncthreads();
    float top = score[0]; int best = ids[d * K];
#pragma unroll
    for (int c = 1; c < K; ++c) {
      const int id = ids[d * K + c];
      if (score[c] > top || (score[c] == top && id < best)) { top = score[c]; best = id; }
    }
    before = best; known = true;
    if (threadIdx.x == 0) {
      drafts[d] = best;
      float next = -3.402823466e38f, sum = 0.f;
#pragma unroll
      for (int c = 0; c < K; ++c) if (ids[d * K + c] != best) next = fmaxf(next, score[c]);
      // Against the best of the others, so that a distant field does not underflow to a sum of 0.
#pragma unroll
      for (int c = 0; c < K; ++c) if (ids[d * K + c] != best) sum += expf(score[c] - next);
      confidence[d] = (top - next) - logf(sum);
    }
    __syncthreads();
  }
}
"#;

/// The drafter's module for the plan `p` on `t`, whose target model has `p.streams` residual streams.
/// A manifest grid is the one of a full block (or a full prompt window); a launch sets its own rows.
pub fn generate(p: &DrafterPlan, t: &Target) -> Generated {
    let s = &p.spec;
    let mut kernels = vec![];
    let mut src = fill(PRELUDE, &[("MODEL", "the DFlash2 drafter".into()), ("ARCH", t.arch.into())]);
    let mut add = |entry: String, grid: [u32; 3], block: u32, dyn_smem: u32, args: &[&'static str]| {
        kernels.push(KernelEntry { entry, file: "model.cu".into(), grid, block, dyn_smem, status: "generated", args: args.to_vec() });
    };
    for g in &p.gemvs {
        let entry = gemv_entry(&g.linear, g.rows);
        src += &staged_width_source(&entry, g, None, g.staging);
        add(entry, [g.grid, 1, 1], g.warps_per_block * 32, g.smem_bytes, GEMV_ARGS);
    }
    for g in &p.context_gemms {
        src += &gemm_source(&GemmTile { linear: format!("dflash_{}", g.linear), ..g.clone() }, GemmOut::Bf16);
        add(gemm_entry(&g.linear), [g.grid(g.m), 1, 1], g.warps * 32, g.smem_bytes, GEMM_ARGS);
    }
    let (rows, window, hv) = (MAX_BLOCK_ROWS, s.window, s.hidden / 8);
    src += &fill(HELPERS, &[("CONV_GROUPS", s.conv_groups().to_string()), ("H", s.hidden.to_string()), ("LAYERS", s.layers.to_string()),
        ("HEADS", s.heads.to_string()), ("KVH", s.kv_heads.to_string()), ("RING", p.ring.to_string()), ("WINDOW", window.to_string()), ("MAX_POS", p.max_pos.to_string()), ("VOCAB", s.vocab.to_string()), ("EPS", format!("{:e}", s.rms_eps))]);
    let inv_freq = crate::qsa::inv_freq(s.rope_theta, s.head_dim).iter().map(|f| format!("{f:e}f")).collect::<Vec<_>>().join(", ");
    src += &fill(CONTEXT, &[("STREAMS", p.streams.to_string()), ("TAPS", s.taps.len().to_string()), ("INV_FREQ", inv_freq)]);
    add("dflash_tap".into(), [window, 1, 1], hv, 0, TAP_ARGS);
    add("dflash_context_norm".into(), [window, 1, 1], hv, 0, CONTEXT_NORM_ARGS);
    add("dflash_rotary".into(), [window, 1, 1], 64, 0, ROTARY_ARGS);
    add("dflash_context_append".into(), [s.kv_heads / 8 * s.layers, window, 1], 64, 0, CONTEXT_APPEND_ARGS);
    src += &fill(BLOCK, &[("MASK", s.mask_token.to_string())]);
    add("dflash_embed".into(), [rows, 1, 1], hv, 0, EMBED_ARGS);
    add("dflash_conv_in".into(), [rows, 1, 1], hv, 0, CONV_IN_ARGS);
    add("dflash_conv_out".into(), [rows, 1, 1], hv, 0, CONV_OUT_ARGS);
    add("dflash_block_append".into(), [(s.heads + s.kv_heads) / 8, rows, 1], 64, 0, BLOCK_APPEND_ARGS);
    src += &fill(ATTN_SHAPE, &[("SPLITS", p.attn.splits.to_string()), ("TILE", ATTN_KEY_TILE.to_string()), ("MAX_ROWS", rows.to_string())]);
    for r in 2..=rows {
        src += &fill(if r >= p.attn.tensor_from { ATTN_MMA } else { ATTN }, &[("ENTRY", attn_entry(r)), ("ROWS", r.to_string()), ("THREADS", ATTN_THREADS.to_string()), ("CTAS", p.attn.ctas_per_sm.to_string())]);
        add(attn_entry(r), [s.kv_heads, p.attn.splits, 1], ATTN_THREADS, 0, ATTN_ARGS);
    }
    src += ATTN_MERGE;
    add("dflash_attn_merge".into(), [s.heads, rows, 1], s.head_dim, 0, ATTN_MERGE_ARGS);
    src += &written_input(fill(SILU_MUL, &[("INTER", s.intermediate.to_string())]), "gate_up").replace("\nsilu_mul(", "\ndflash_silu_mul(").replace("  using namespace silu_ns;\n", "  using namespace silu_ns;\n  pdl_entry();\n");
    add("dflash_silu_mul".into(), [(s.intermediate / 8).div_ceil(256), rows, 1], 256, 0, SILU_ARGS);
    src += &fill(TOPK, &[("PER_THREAD", TOPK_PER_THREAD.to_string()), ("THREADS", TOPK_THREADS.to_string()), ("VOCAB", s.vocab.to_string()), ("K", s.top_k.to_string())]);
    add("dflash_topk".into(), [p.topk_slices(), MAX_DRAFTS, 1], TOPK_THREADS, 0, TOPK_ARGS);
    add("dflash_topk_merge".into(), [MAX_DRAFTS, 1, 1], TOPK_THREADS, 0, TOPK_MERGE_ARGS);
    src += &fill(SELECT, &[("K", s.top_k.to_string()), ("RANK", s.selector_rank.to_string()), ("MAX_DRAFTS", MAX_DRAFTS.to_string())]);
    add("dflash_select".into(), [1, 1, 1], s.top_k * 32, 0, SELECT_ARGS);
    let pdl = pdl_kernels(&src, &kernels);
    Generated { arch: t.arch.into(), cache_key: source_digest(&src), files: vec![("model.cu".into(), src)], kernels, pdl }
}
