//! SHA-1269: opening a checkpoint and copying it to the GPU leave its bytes out of the page cache.
//! On GB10, GPU memory is system RAM, and a checkpoint left in the cache squeezes free memory just
//! as the driver allocates the context and the weights.
//!
//! Linux only: the advice is `posix_fadvise(POSIX_FADV_DONTNEED)`, and residency is read back with
//! `mincore`. On a filesystem that ignores the advice (tmpfs keeps its pages), the tests say so and
//! check nothing.
#![cfg(target_os = "linux")]

use anyhow::Result;
use sparkforge::load_plan::{load_prefetching, plan, verify, Device, PleMode};
use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint, TensorInfo};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

mod common;

/// GPU memory as host vectors.
struct Host;

impl Device for Host {
    type Buf = Vec<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<Vec<u8>> {
        Ok(vec![0; bytes])
    }
    fn write(&mut self, buf: &mut Vec<u8>, off: usize, src: &[u8]) -> Result<()> {
        buf[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }
    fn read(&mut self, buf: &Vec<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&buf[off..off + dst.len()]);
        Ok(())
    }
}

fn page() -> u64 {
    // SAFETY: sysconf only reads a system constant.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

/// Which pages of `path` are in the page cache.
fn resident(path: &Path) -> Vec<bool> {
    let f = File::open(path).unwrap();
    let len = f.metadata().unwrap().len() as usize;
    let mut v = vec![0u8; len.div_ceil(page() as usize)];
    // SAFETY: a read-only shared mapping of an open file, unmapped before it is dropped; mincore
    // writes one byte per page of the mapping into `v`, which has exactly that many.
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0);
        assert_ne!(p, libc::MAP_FAILED, "mapping {}", path.display());
        assert_eq!(libc::mincore(p, len, v.as_mut_ptr()), 0, "mincore on {}", path.display());
        libc::munmap(p, len);
    }
    v.into_iter().map(|b| b & 1 == 1).collect()
}

/// Leaves all of `path` in the page cache, clean. False when this filesystem keeps pages the advice
/// asks it to drop, so nothing about the loader can be observed here.
fn cache_fully(path: &Path) -> bool {
    let f = File::open(path).unwrap();
    f.sync_all().unwrap();
    // SAFETY: posix_fadvise only reads its arguments.
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    if resident(path).iter().any(|&r| r) {
        eprintln!("{}: this filesystem ignores POSIX_FADV_DONTNEED; nothing to check", path.display());
        return false;
    }
    std::fs::read(path).unwrap();
    assert!(resident(path).iter().all(|&r| r), "{} did not stay in the page cache after a full read", path.display());
    true
}

/// The pages lying wholly inside tensor `t`, the only ones the advice can drop.
fn inner_pages(t: &TensorInfo) -> std::ops::Range<usize> {
    let p = page();
    let (first, end) = (t.start.div_ceil(p) as usize, (t.end / p) as usize);
    // A tensor inside one page has none.
    first..end.max(first)
}

fn count(r: &[bool], pages: std::ops::Range<usize>) -> (usize, usize) {
    let n = pages.len();
    (r[pages].iter().filter(|&&x| x).count(), n)
}

#[test]
fn opening_a_snapshot_leaves_its_verified_blob_out_of_the_page_cache() {
    // A 32 MiB tensor, hashed in several 4 MiB chunks.
    const N: usize = 32 << 20;
    let mut h = serde_json::to_vec(&serde_json::json!({"w": {"dtype": "U8", "shape": [N], "data_offsets": [0, N]}})).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend(&h);
    bytes.extend((0..N).map(|i| (i % 251) as u8));
    let name: String = {
        use sha2::Digest;
        sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect()
    };
    let root = common::dir("page-cache-blob");
    let blobs = root.join("blobs");
    let snap = root.join("snapshots").join("abc123");
    std::fs::create_dir(&blobs).unwrap();
    std::fs::create_dir_all(&snap).unwrap();
    let blob = blobs.join(&name);
    std::fs::write(&blob, &bytes).unwrap();
    std::os::unix::fs::symlink(format!("../../blobs/{name}"), snap.join("model.safetensors")).unwrap();
    if !cache_fully(&blob) {
        return;
    }

    let ck = Checkpoint::open(&snap).expect("the snapshot opens");
    let (cached, pages) = count(&resident(&blob), inner_pages(&ck.tensors["w"]));
    // The header is read after verification and pulls a readahead window back in behind it; every
    // other page was hashed and dropped. Before the change, all of them stayed cached.
    assert!(cached * 4 <= pages, "{cached} of the tensor's {pages} pages are still cached after the open");
}

/// GPU memory as host vectors, noting at each write how many pages of `file` are cached.
struct Probe<'a> {
    file: &'a Path,
    most: usize,
}

impl Device for Probe<'_> {
    type Buf = Vec<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<Vec<u8>> {
        Host.alloc(bytes)
    }
    fn write(&mut self, buf: &mut Vec<u8>, off: usize, src: &[u8]) -> Result<()> {
        self.most = self.most.max(resident(self.file).iter().filter(|&&r| r).count());
        Host.write(buf, off, src)
    }
    fn read(&mut self, buf: &Vec<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        Host.read(buf, off, dst)
    }
}

#[test]
fn copying_and_reading_back_keep_little_of_the_checkpoint_cached_and_leave_none() {
    // The tiny hybrid model with a PLE table of 21.6 MB (4 shards of 600,000 rows of 8 + 1 bytes),
    // so the file spans thousands of pages.
    const K: i64 = 40_000;
    let sizes = common::TINY_VOCAB_SIZES.map(|s| s * K);
    let s0 = sparkforge::config::ModelSpec::from_json(&common::tiny_config().to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s0, "layers.1.ple", common::TINY_TABLE_ROWS * K as usize);
    let d = common::write_hybrid("page-cache-copy", &common::tiny_config(), &ts, &sizes);
    let file = d.join("model.safetensors");
    let dir = resolve_checkpoint_dir(&d).unwrap();
    let (s, ck) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
    let pages = resident(&file).len();
    assert!(pages > 5000, "the checkpoint spans {pages} pages");
    let cached = || resident(&file).iter().filter(|&&r| r).count();

    for mode in [PleMode::Resident, PleMode::Disk] {
        let plan = plan(&ck, &s, mode).unwrap();
        // From a cold cache, the copy's own reads are all that is cached.
        if !cache_fully(&file) {
            return;
        }
        drop_all(&file);
        let mut probe = Probe { file: &file, most: 0 };
        // A 1 MiB prefetch window (256 pages), against the copy's 1 GiB on a real checkpoint.
        let bufs = load_prefetching(&mut probe, &ck, &plan, 1 << 20, 1 << 20).unwrap();
        // Without the advice the copy ends with everything it read cached (all of the file in
        // resident mode). With it, each range goes once copied, so what is cached at any write is
        // the range being copied, the prefetch window and readahead past it, and folios cut by
        // tensor edges.
        eprintln!("{mode:?}: at most {} of {pages} pages cached during the copy", probe.most);
        assert!(probe.most * 4 <= pages, "{mode:?}: {} of {pages} pages were cached at once during the copy", probe.most);
        assert_eq!(cached(), 0, "{mode:?}: pages of the checkpoint are still cached after the copy");
        // The read-back reads the checkpoint again and drops it again.
        verify(&mut probe, &ck, &plan, &bufs).unwrap();
        assert_eq!(cached(), 0, "{mode:?}: pages of the checkpoint are still cached after the read-back");
    }
}

/// Drops all of `path` from the page cache.
fn drop_all(path: &Path) {
    let f = File::open(path).unwrap();
    // SAFETY: posix_fadvise only reads its arguments.
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    assert!(resident(path).iter().all(|&r| !r), "{} stayed cached after dropping it", path.display());
}
