//! The per-token decode estimate `verify --bench` prints, from isolated kernel timings (host only,
//! so `cargo test` covers the arithmetic without a GPU).
use crate::plan::Plan;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};

/// One `verify` result row.
#[derive(Clone, Debug)]
pub struct Row {
    pub kernel: String,
    pub case: String,
    pub err: f64,
    pub us: Option<f64>,
    pub gbs: Option<f64>,
    /// The generated kernel entries this row checks: the one it is named for, or a shared row's
    /// kernels ([`Rows::case`]). A whole-step row ([`STEP_CHECKS`]) runs every kernel of the step;
    /// it lists only its own label. `verify --allow-gaps` marks a row as a stand-in from these.
    pub covers: Vec<String>,
    /// True when the check did not run because an input it needs was not given (`case` says
    /// which): the row neither passes nor fails, and is not counted as verified.
    pub skipped: bool,
}

impl Row {
    /// A row for a check that did not run because an input it needs was not given, saying which
    /// in `case`. Its error is NaN, so a reader that ignores `skipped` sees a failure, not a pass.
    pub fn skip(kernel: &str, case: String) -> Row {
        Row { kernel: kernel.into(), case, err: f64::NAN, us: None, gbs: None, covers: vec![kernel.into()], skipped: true }
    }
}

/// The rows of `verify`'s whole-step checks, which run every kernel of a decode or prefill step.
pub const STEP_CHECKS: [&str; 2] = ["decode step", "prefill step"];

/// A kernel entry and the function the engine loaded for it, found together by [`Bound::find`].
/// [`Rows::launch`] hands the launch closure this function and records this entry, so a launch is
/// recorded only under the entry whose function ran. `F` is the engine's function type
/// (`cudarc::driver::CudaFunction` in `verify`); host tests use a stand-in.
pub struct Bound<'a, F> {
    entry: &'a str,
    func: &'a F,
}

impl<'a, F> Bound<'a, F> {
    /// Pairs `entry` with the function `find` returns for it, or None if it has none.
    pub fn find<'b: 'a>(entry: &'a str, find: impl FnOnce(&str) -> Option<&'b F>) -> Option<Self> where F: 'b {
        Some(Bound { entry, func: find(entry)? })
    }

    pub fn entry(&self) -> &str {
        self.entry
    }
}

/// `verify`'s one accumulator: the result rows, the kernel entries they cover, and the launches
/// recorded in the open shared-row case. A row covers the kernel it is named for. A shared row is
/// pushed only through its [`Case`] ([`Case::push`]) and covers the kernels the case names only
/// when the case recorded a launch of each ([`Rows::launch`]); otherwise each of them gets a
/// failing row. [`Rows::finish`] appends a failing row for each kernel of an abandoned case and
/// for each generated kernel no row covered. Interior mutability lets a check's launch closures
/// record through a shared reference.
///
/// Cases and launches live in the same value as the rows, so a case cannot record into one log
/// while another is finished: [`Rows::finish`] consumes the accumulator, and an open [`Case`]
/// borrows it, so finishing with a case open does not compile:
///
/// ```compile_fail
/// # let g = sparkforge::codegen::Generated { arch: String::new(), cache_key: String::new(), files: vec![], kernels: vec![], pdl: vec![] };
/// let rows = sparkforge::estimate::Rows::default();
/// let case = rows.case(&["attn_decode_split", "attn_decode_combine"], "attn_decode (split+combine)", "seq 1000");
/// let table = rows.finish(&g, |_| true); // error: `rows` is borrowed by `case`
/// drop(case);
/// ```
///
/// Ending the case first compiles, and the abandoned case fails both its kernels:
///
/// ```
/// # let g = sparkforge::codegen::Generated { arch: String::new(), cache_key: String::new(), files: vec![], kernels: vec![], pdl: vec![] };
/// let rows = sparkforge::estimate::Rows::default();
/// let case = rows.case(&["attn_decode_split", "attn_decode_combine"], "attn_decode (split+combine)", "seq 1000");
/// drop(case);
/// let table = rows.finish(&g, |_| true);
/// assert_eq!(table.len(), 2);
/// assert!(table.iter().all(|r| r.err.is_infinite() && r.case.ends_with("ended without its row")));
/// ```
///
/// `std::mem::forget` on a case ends its borrow without running its drop, so no failing rows are
/// queued; [`Rows::finish`] panics instead of returning a table without them.
#[derive(Default)]
pub struct Rows {
    rows: RefCell<Vec<Row>>,
    checked: RefCell<BTreeSet<String>>,
    /// The entries launched since the open case began.
    launched: RefCell<BTreeSet<String>>,
    /// Failing rows from cases that ended without their row, appended by [`Rows::finish`].
    abandoned: RefCell<Vec<Row>>,
    /// Whether a [`Case`] is open: cases do not nest, since each empties the launch record.
    open: Cell<bool>,
    /// How many cases have opened, so a launch can tell whether the case it started in is still
    /// the open one when it returns.
    serial: Cell<u64>,
}

impl Rows {
    /// Appends a row for one kernel, which covers the kernel it is named for.
    pub fn push(&self, row: Row) {
        self.checked.borrow_mut().insert(row.kernel.clone());
        self.rows.borrow_mut().push(row);
    }

    /// The rows alone, for a caller that ran some checks and not the whole of `verify`: nothing says
    /// which kernels no row covered.
    pub fn take(self) -> Vec<Row> {
        self.rows.into_inner()
    }

    /// The microseconds of the last timed row pushed for `kernel`, if any.
    pub fn us(&self, kernel: &str) -> Option<f64> {
        self.rows.borrow().iter().rev().find_map(|r| (r.kernel == kernel).then_some(r.us).flatten())
    }

    /// The weight GB/s of the last timed row pushed for `kernel`, if any.
    pub fn gbs(&self, kernel: &str) -> Option<f64> {
        self.rows.borrow().iter().rev().find_map(|r| (r.kernel == kernel).then_some(r.gbs).flatten())
    }

    /// The error of the last row pushed for `kernel`, if any.
    pub fn err(&self, kernel: &str) -> Option<f64> {
        self.rows.borrow().iter().rev().find(|r| r.kernel == kernel).map(|r| r.err)
    }

    /// Runs `launch` with `k`'s function and, if it returns Ok, records `k`'s entry as launched in
    /// the open case. Returns `launch`'s result unchanged. The launch counts only for the case that
    /// was open when it started and is still open when it returns: a launch outside any case, or
    /// one whose closure opened or ended a case, counts for none. An entry already recorded
    /// allocates nothing, so a timed loop pays only the lookup.
    ///
    /// The closure is trusted to launch the function it is given: one that returns Ok without
    /// launching it is still recorded. `verify`'s launch closures each build their launch from that
    /// function and nothing else.
    pub fn launch<F, T, E>(&self, k: &Bound<'_, F>, launch: impl FnOnce(&F) -> Result<T, E>) -> Result<T, E> {
        let case = || self.open.get().then(|| self.serial.get());
        let started_in = case();
        let result = launch(k.func);
        if result.is_ok() && started_in.is_some() && case() == started_in {
            let mut set = self.launched.borrow_mut();
            if !set.contains(k.entry) {
                set.insert(k.entry.to_owned());
            }
        }
        result
    }

    /// Opens one shared-row case: the row labelled `kernel` that covers the kernels in `names`, for
    /// `case` (for example `seq 1000`). Empties the launch record, so launches from before the case
    /// never count for it. The case ends when [`Case::push`] pushes its row; if it drops first (a
    /// return, a `continue`, an error), each kernel in `names` gets a failing row in
    /// [`Rows::finish`], so an earlier case's row cannot hide it. Bind it to a named variable
    /// (`let case = ...`).
    ///
    /// # Panics
    /// If another case is still open.
    #[must_use = "a case that drops without pushing its row fails its kernels"]
    pub fn case(&self, names: &[&str], kernel: &str, case: &str) -> Case<'_> {
        assert!(!self.open.replace(true), "a shared-row case is already open; cases do not nest");
        self.serial.set(self.serial.get() + 1);
        self.launched.borrow_mut().clear();
        Case { rows: self, names: names.iter().map(|n| n.to_string()).collect(), kernel: kernel.into(), case: case.into(), pushed: false }
    }

    /// Appends `row` and covers the kernels in `names` if each is in `launched`; otherwise pushes a
    /// failing row for every kernel in `names`, and returns false. A kernel without a recorded
    /// launch says so; one with a launch names the kernels that had none. Private: the only
    /// evidence a shared row takes is its case's recorded launches ([`Case::push`]).
    fn push_shared(&self, names: &[&str], launched: &BTreeSet<String>, row: Row) -> bool {
        let missing: Vec<&str> = names.iter().copied().filter(|n| !launched.contains(*n)).collect();
        if !missing.is_empty() {
            for &name in names {
                let case = if missing.contains(&name) {
                    format!("no recorded launch for the {} row ({})", row.kernel, row.case)
                } else {
                    format!("the {} row ({}) was not pushed: no recorded launch of {}", row.kernel, row.case, missing.join(", "))
                };
                self.push(Row { kernel: name.into(), case, err: f64::INFINITY, us: None, gbs: None, covers: vec![name.into()], skipped: false });
            }
            return false;
        }
        self.checked.borrow_mut().extend(names.iter().map(|e| e.to_string()));
        self.rows.borrow_mut().push(row);
        true
    }

    /// Every row, then a failing row for each kernel of a case that ended without its row, then
    /// one for each kernel `g` generated that no row covered ([`crate::codegen::unchecked_rows`]);
    /// `loaded` says whether the engine has its function. Consumes the accumulator, so a live case
    /// cannot still be open (it would borrow it) and no launch can be recorded afterwards.
    ///
    /// # Panics
    /// If a case is still marked open: one passed to `std::mem::forget` never ran its drop, so its
    /// failing rows were never queued and an earlier case's row could otherwise cover its kernels.
    pub fn finish(self, g: &crate::codegen::Generated, loaded: impl Fn(&str) -> bool) -> Vec<Row> {
        assert!(!self.open.get(), "verify finished with a shared-row case still open (forgotten instead of dropped)");
        for row in self.abandoned.take() {
            self.push(row);
        }
        let unchecked = crate::codegen::unchecked_rows(g, &self.checked.borrow(), loaded);
        let mut rows = self.rows.into_inner();
        rows.extend(unchecked);
        rows
    }
}

/// One open shared-row case ([`Rows::case`]). [`Case::push`] ends it with its row; dropping it
/// without one leaves a failing row for each of its kernels. The next case empties the launch
/// record when it opens, so no launch outlives its case.
pub struct Case<'a> {
    rows: &'a Rows,
    names: Vec<String>,
    kernel: String,
    case: String,
    pushed: bool,
}

impl Case<'_> {
    /// Ends the case with its row: labelled with the case's kernel, for `case`, pushed into the
    /// case's accumulator only if every kernel the case names has a launch recorded since the case
    /// opened. Otherwise the row is dropped, every kernel the case names gets a failing row (so an
    /// earlier row covering it does not hide this case), and this returns false: a case either
    /// pushes its row or fails all its kernels. The row's own label covers nothing, even if it
    /// matches a kernel's name.
    pub fn push(mut self, case: String, err: f64, us: Option<f64>, gbs: Option<f64>) -> bool {
        self.pushed = true;
        let launched = std::mem::take(&mut *self.rows.launched.borrow_mut());
        let names: Vec<&str> = self.names.iter().map(String::as_str).collect();
        let covers = self.names.clone();
        self.rows.push_shared(&names, &launched, Row { kernel: self.kernel.clone(), case, err, us, gbs, covers, skipped: false })
    }
}

impl Drop for Case<'_> {
    fn drop(&mut self) {
        self.rows.open.set(false);
        if !self.pushed {
            let case = format!("the {} case ({}) ended without its row", self.kernel, self.case);
            let failing = self.names.iter().map(|n| Row { kernel: n.clone(), case: case.clone(), err: f64::INFINITY, us: None, gbs: None, covers: vec![n.clone()], skipped: false });
            self.rows.abandoned.borrow_mut().extend(failing);
        }
    }
}

/// Sum of isolated kernel times for one decode token (no launch gaps, no graph). None if a kernel
/// the token needs was not generated or not timed. With a timed `moe layer` row (the whole MoE layer
/// after attention, router included, as `verify` measures it), that row stands for the layer's MoE.
/// Otherwise an expert GEMV counts once per active expert, except a grouped one (NVFP4, one launch
/// for every active expert), which counts once per layer. A shared expert adds its two GEMVs and
/// one SiLU-and-multiply, and has no estimate when its width differs from the routed one (the only
/// width `silu_mul` is generated at).
pub fn token_estimate_us(p: &Plan, rows: &[Row]) -> Option<f64> {
    let t: HashMap<&str, f64> = rows.iter().filter_map(|r| Some((r.kernel.as_str(), r.us?))).collect();
    let g = |k: &str| t.get(k).copied();
    // Launches per layer of a routed-expert GEMV: one when grouped, else one per active expert.
    let launches = |linear: &str, active: u32| {
        let grouped = p.gemv.iter().any(|g| g.linear == linear && g.fp4.as_ref().is_some_and(|f| f.experts > 0));
        if grouped { 1.0 } else { active as f64 }
    };
    let mut layer = 2.0 * g("rmsnorm")? + g("gemv_qkv_proj")? + g("rope_kv_append")? + g("attn_decode (split+combine)")? + g("gemv_o_proj")?;
    match &p.model.moe {
        None => layer += g("gemv_gate_up_proj")? + g("silu_mul")? + g("gemv_down_proj")?,
        Some(_) if g("moe layer").is_some() => layer += g("moe layer")?,
        Some(e) => {
            let k = e.experts_per_tok;
            layer += g("gemv_router")? + launches("expert_gate_up", k) * g("gemv_expert_gate_up")? + k as f64 * g("silu_mul")?
                + launches("expert_down", k) * g("gemv_expert_down")?;
            if e.shared_experts > 0 {
                // The shared expert has its own SiLU-and-multiply between its GEMVs. `silu_mul` is
                // generated at the routed width only, so a shared expert of another width has no
                // activation kernel yet, and the token cannot be estimated.
                if e.shared_intermediate != e.expert_intermediate {
                    return None;
                }
                layer += g("gemv_shared_gate_up")? + g("silu_mul")? + g("gemv_shared_down")?;
            }
        }
    }
    Some(p.model.layers as f64 * layer + g("rmsnorm")? + g("gemv_lm_head")?)
}

/// The kernels of a width-M verify step that have width variants, from isolated kernel times
/// (gpu-verification "Width variants are timed against M = 1 in the same session"): each decode
/// GEMV width variant `verify` timed, times its launches per token, plus per MoE layer the width
/// router and the width F9 layer (timed at the recorded routes' U), against the same kernels at
/// M = 1 run for M single-token steps (the `moe layer` row for the MoE: router and F9 layer,
/// PDL-chained), plus the GDN recurrence per GDN layer. Kernels without width variants (attention, norms, gathers)
/// are in neither sum. The width F9 layer computes the shared expert, as the `moe layer` row does,
/// so with it the standalone shared-expert GEMVs ([`MIXED_LAYER_SHARED`]) are in neither sum either.
#[derive(Debug, Clone, PartialEq)]
pub struct WidthStep {
    pub rows: u32,
    /// The distinct experts the MoE time assumed (`moe::recorded_u`), when the model has an F9 width layer.
    pub u: Option<u32>,
    pub width_us: f64,
    pub m1_us: f64,
    /// Kernels summed on each side.
    pub kernels: usize,
}

/// A `WidthStep` per verify width of `p` whose kernels are all timed in `rows`; a width with an
/// untimed kernel (or none) is left out.
/// The shared expert's GEMVs, which the mixed MoE layer computes inside its own kernels.
pub const MIXED_LAYER_SHARED: [&str; 2] = ["shared_gate_up", "shared_down"];

pub fn width_step_estimates(p: &Plan, rows: &[Row]) -> Vec<WidthStep> {
    let t: HashMap<&str, f64> = rows.iter().filter_map(|r| Some((r.kernel.as_str(), r.us?))).collect();
    let present = |k: &str| rows.iter().any(|r| r.kernel == k);
    let linears = crate::plan::linears(&p.model);
    // Launches per token of a linear: the hybrid plan's op count, else the linear's own, else 1
    // (the LM head).
    let per_token = |l: &str| -> f64 {
        p.ops.iter().find(|o| o.name == l).map(|o| o.per_token as f64)
            .or_else(|| linears.iter().find(|x| x.name == l).map(|x| x.per_token as f64))
            .unwrap_or(1.0)
    };
    let layers = p.model.layers as f64;
    let mut out = vec![];
    'width: for &m in &p.verify_rows {
        let (mut width_us, mut m1_us, mut kernels) = (0.0, 0.0, 0);
        let mixed = p.moe_mixed_widths.iter().any(|w| w.rows == m);
        for g in p.gemv_widths.iter().filter(|g| g.rows == m && !(mixed && MIXED_LAYER_SHARED.contains(&g.linear.as_str()))) {
            let (base, entry) = (format!("gemv_{}", g.linear), format!("gemv_{}_m{m}", g.linear));
            // A variant `verify` has no row for was not generated (its class has its own kernel).
            if !present(&entry) { continue; }
            // A 12-bit HyperConnection down kernel's M = 1 row is timed with planted escapes; its
            // width variants are timed without, so the M = 1 side takes the escape-free row, and
            // without it the width has no estimate (no fallback to the planted-escape time).
            let packed_down = g.bf12 && g.hc.as_ref().is_some_and(|h| h.kind == "down");
            let one = if packed_down { t.get(format!("{base} escape-free").as_str()) } else { t.get(base.as_str()) };
            let (Some(w), Some(one)) = (t.get(entry.as_str()), one) else { continue 'width };
            width_us += per_token(&g.linear) * w;
            m1_us += m as f64 * per_token(&g.linear) * one;
            kernels += 1;
        }
        let mut u = None;
        if p.moe_mixed_widths.iter().any(|w| w.rows == m) {
            let (Some(r), Some(f), Some(one)) = (t.get(format!("moe_router_m{m}").as_str()), t.get(format!("moe_mixed_gate_up_m{m}").as_str()), t.get("moe layer"))
                else { continue };
            width_us += layers * (r + f);
            m1_us += m as f64 * layers * one;
            kernels += 1;
            u = Some(crate::moe::recorded_u(m as usize) as u32);
        }
        if p.gdn_widths.iter().any(|w| w.rows == m) {
            let (Some(w), Some(one)) = (t.get(format!("gdn_recurrence_m{m}").as_str()), t.get("gdn_recurrence")) else { continue };
            width_us += per_token("gdn_recurrence") * w;
            m1_us += m as f64 * per_token("gdn_recurrence") * one;
            kernels += 1;
        }
        if kernels > 0 {
            out.push(WidthStep { rows: m, u, width_us, m1_us, kernels });
        }
    }
    out
}

/// The occupancy clause of a width row: the registers a thread and CTAs per SM of the kernel as
/// NVRTC compiled it, and for a 12-bit row whether that matches the CTAs per SM the plan assumed
/// from nvcc's register count (design D8).
pub fn width_occupancy(regs: i32, ctas: u32, planned: Option<u32>) -> String {
    let mut s = format!("{regs} registers, {ctas} CTAs per SM");
    match planned {
        Some(p) if p == ctas => s += " as planned",
        Some(p) => s += &format!(" where the plan assumed {p} from nvcc's registers"),
        None => {}
    }
    s
}

/// The clause a width row gains for one other staging of its activations (task 3.2): the staging,
/// its dynamic shared memory, whether every row kept the M = 1 bits, and with `--bench` its GB/s as
/// a percentage of the M = 1 kernel's from the same run.
pub fn staging_clause(label: &str, smem: u32, gbs: Option<f64>, m1_gbs: Option<f64>, same_bits: bool) -> String {
    let bits = if same_bits { "same bits" } else { "ROWS DIFFER FROM M = 1" };
    match (gbs, m1_gbs) {
        (Some(g), Some(one)) => format!("; {label} ({smem} B): {g:.0} GB/s = {:.1}% of M = 1, {bits}", 100.0 * g / one),
        (Some(g), None) => format!("; {label} ({smem} B): {g:.0} GB/s, {bits}"),
        (None, _) => format!("; {label} ({smem} B): {bits}"),
    }
}

/// The bandwidth clause a width variant's row ends with (task 5.1): its GB/s as a percentage of
/// `base`'s (the M = 1 kernel) from the same run, or a note that `base` was not timed.
pub fn width_share(gbs: f64, base: &str, m1_gbs: Option<f64>) -> String {
    match m1_gbs {
        Some(one) => format!(", {gbs:.0} GB/s = {:.1}% of {base}'s {one:.0} GB/s in this run", 100.0 * gbs / one),
        None => format!(", {gbs:.0} GB/s ({base} untimed)"),
    }
}

/// A width check's per-row errors against f64 (gpu-verification "Width variants are checked
/// against f64"): the worst, and every row over `tol`, so a failure can name its row even when
/// every row has the M = 1 bits. A NaN error is over `tol` and counts as infinite.
pub fn rows_off_reference(errs: &[f64], tol: f64) -> (f64, Vec<usize>) {
    let worst = errs.iter().fold(0f64, |a, &e| if e.is_nan() { f64::INFINITY } else { a.max(e) });
    (worst, errs.iter().enumerate().filter(|(_, e)| e.is_nan() || **e > tol).map(|(i, _)| i).collect())
}

/// The report note for the rows [`rows_off_reference`] found (`what` is ROWS or TOKENS), or None.
pub fn rows_off_note(what: &str, off: &[usize], width: usize) -> Option<String> {
    (!off.is_empty()).then(|| format!("{what} {off:?} OFF THE f64 REFERENCE AT WIDTH {width}"))
}

/// The report line of `w`.
pub fn width_step_line(w: &WidthStep) -> String {
    let u = w.u.map_or(String::new(), |u| format!(", MoE at U = {u} (recorded routes)"));
    format!("verify step at width {}, sum of isolated times of the {} widened kernel classes{u}: {:.2} ms against {:.2} ms for {} single-token steps of the same kernels ({:.2}x); attention and norms not included",
        w.rows, w.kernels, w.width_us / 1e3, w.m1_us / 1e3, w.rows, w.m1_us / w.width_us)
}

/// Prefill time for the planned prompt length from isolated kernel times: per layer the q/k/v,
/// o_proj and MLP GEMMs (for MoE, the router, one expert GEMM pair per expert the prompt can reach
/// at the planned tokens per expert, and the shared expert's pair) and `attn_prefill` over the whole prompt from position
/// 0, then `gemv_lm_head` once for the last position. Norms, RoPE and activations are not included.
/// Returns (microseconds, prompt tokens), or the name of the kernel that has no timing.
pub fn prefill_estimate_us(p: &Plan, rows: &[Row]) -> Result<(f64, u32), String> {
    let t: HashMap<&str, f64> = rows.iter().filter_map(|r| Some((r.kernel.as_str(), r.us?))).collect();
    let g = |k: &str| t.get(k).copied().ok_or_else(|| format!("{k} was not generated or not timed"));
    let tokens = p.gemm.iter().find(|t| t.linear == "qkv_proj").ok_or("no qkv_proj GEMM is planned")?.m;
    // attn_prefill is timed at several prompt lengths; the estimate takes the planned one.
    let attn_case = format!("{tokens} rows from position 0,");
    let attn = rows.iter().find(|r| r.kernel == "attn_prefill" && r.case.starts_with(&attn_case)).and_then(|r| r.us)
        .ok_or_else(|| format!("attn_prefill at {tokens} rows was not generated or not timed"))?;
    let mut layer = g("gemm_qkv_proj")? + attn + g("gemm_o_proj")?;
    match &p.model.moe {
        None => layer += g("gemm_gate_up_proj")? + g("gemm_down_proj")?,
        Some(e) => {
            // A prompt of T tokens routes each to `experts_per_tok` experts, so it reaches at most
            // T x experts_per_tok of them.
            let reached = (tokens as u64 * e.experts_per_tok as u64).min(e.num_experts as u64);
            layer += g("gemm_router")? + reached as f64 * (g("gemm_expert_gate_up")? + g("gemm_expert_down")?);
            if e.shared_experts > 0 {
                layer += g("gemm_shared_gate_up")? + g("gemm_shared_down")?;
            }
        }
    }
    Ok((p.model.layers as f64 * layer + g("gemv_lm_head")?, tokens))
}

/// Worst per-element error; NaN or inf on the GPU side counts as infinite error.
pub fn max_err(gpu: &[f32], r: &[f64]) -> f64 {
    assert_eq!(gpu.len(), r.len());
    let amax = r.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-30);
    gpu.iter()
        .zip(r)
        .map(|(&g, &r)| {
            let d = (g as f64 - r).abs() / (r.abs() + 1e-2 * amax);
            if d.is_finite() { d } else { f64::INFINITY }
        })
        .fold(0.0, f64::max)
}

/// Worst |gpu - ref| over the tensor's largest |ref|. A difference that is not finite (NaN or inf
/// on either side) counts as infinite error, so the result is never NaN and folding it with
/// `f64::max` never drops a failure. Used where both sides round every op to bf16 (the
/// decode-step check and `generate --check`): a 1-ulp difference in one op's output is expected there, and a residual add that cancels to near zero
/// turns it into a large per-element relative error, so the error is measured against the scale
/// of the whole tensor instead.
pub fn max_err_scaled(gpu: &[f32], r: &[f64]) -> f64 {
    assert_eq!(gpu.len(), r.len());
    let amax = r.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-30);
    gpu.iter()
        .zip(r)
        .map(|(&g, &r)| {
            let d = (g as f64 - r).abs() / amax;
            if d.is_finite() { d } else { f64::INFINITY }
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::{Bound, Row, Rows};

    /// `err` gives the last row pushed for a kernel, so a timing-only row can carry that kernel's
    /// measured error (codex-review on PR #114), and nothing for a kernel with no row.
    #[test]
    fn err_is_the_last_row_for_the_kernel() {
        let rows = Rows::default();
        let row = |kernel: &str, err: f64| Row { kernel: kernel.into(), case: String::new(), err, us: None, gbs: None, covers: vec![kernel.into()], skipped: false };
        rows.push(row("gemv_hc_up", 1e-3));
        rows.push(row("gemv_hc_down_inject", 2e-3));
        rows.push(row("gemv_hc_up", 0.5));
        assert_eq!(rows.err("gemv_hc_up"), Some(0.5));
        assert_eq!(rows.err("gemv_hc_down_inject"), Some(2e-3));
        assert_eq!(rows.err("gemv_hc_down_final"), None);
    }

    /// A launch outside any case records nothing, so the launch record holds no entries for the
    /// next case to clear (codex-review fp:f5afdb6ebe39). A launch inside a case still records.
    #[test]
    fn a_launch_outside_any_case_records_nothing() {
        static FUNC: () = ();
        let rows = Rows::default();
        for entry in ["attn_decode_split", "attn_decode_combine", "rmsnorm"] {
            let k = Bound::find(entry, |_| Some(&FUNC)).unwrap();
            rows.launch(&k, |_| Ok::<(), ()>(())).unwrap();
        }
        assert!(rows.launched.borrow().is_empty(), "launches outside any case left {:?}", rows.launched.borrow());
        let case = rows.case(&["attn_decode_split"], "attn_decode (split+combine)", "seq 1");
        let k = Bound::find("attn_decode_split", |_| Some(&FUNC)).unwrap();
        rows.launch(&k, |_| Ok::<(), ()>(())).unwrap();
        assert_eq!(rows.launched.borrow().iter().map(String::as_str).collect::<Vec<_>>(), ["attn_decode_split"]);
        assert!(case.push("seq 1".into(), 0.0, None, None));
    }
}
