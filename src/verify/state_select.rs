//! The round's rollback copy (OpenSpec change `add-mtp-speculative-decoding`, task 3.5; design D3):
//! `state_select` bit for bit, for every j in 0..k and for out-of-range j, over a table of copies
//! shaped like the engine's (a GDN state slot, a conv block, a PLE history block, and sizes that
//! leave a tail after the unrolled loop), with every byte outside the destinations unchanged.
use super::{cfg, kernel, Ctx};
use crate::codegen::STATE_SELECT_COPY_BYTES;
use anyhow::{ensure, Result};
use cudarc::driver::{DevicePtr, PushKernelArg};

impl Ctx<'_> {
    pub(super) fn state_select(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "state_select") else { return Ok(()) };
        let s = self.e.stream().clone();
        let drafts = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        ensure!(drafts > 0, "state_select without an MTP plan");
        let threads = k.grid[0] as usize * k.block as usize;
        // (bytes, stride): one Flash Next GDN state slot (48 value heads x 128 x 128 f32), its conv
        // block (10,240 channels x 3 taps of BF16), one PLE history block (2,560 x 4 streams x 3 taps
        // x 3 of BF16, the arena's `ple_conv` size), a single chunk, and a size past the unrolled loop
        // by one chunk less than the grid, with a stride larger than the copy.
        let shapes = [(3_145_728usize, 3_145_728usize), (61_440, 61_440), (184_320, 184_320), (16, 256),
            (16 * (4 * threads + threads - 1), 16 * (5 * threads) + 256)];
        let mut bufs = vec![];
        let mut host = vec![];
        for (i, &(_, stride)) in shapes.iter().enumerate() {
            // Blocks 0..=k + 1: block 0 is the destination, block i + 1 holds row i's state.
            let data: Vec<u8> = (0..(drafts + 2) * stride).map(|b| (self.rng.next_u64() ^ (i * 131 + b / stride) as u64) as u8).collect();
            bufs.push(s.memcpy_stod(&data)?);
            host.push(data);
        }
        let table: Vec<u8> = bufs.iter().zip(&shapes).flat_map(|(b, &(bytes, stride))| {
            let base = b.device_ptr(&s).0;
            [base, base + stride as u64, stride as u64, bytes as u64].into_iter().flat_map(u64::to_le_bytes)
        }).collect();
        ensure!(table.len() == shapes.len() * STATE_SELECT_COPY_BYTES, "copy table layout");
        let (dtable, dcount) = (s.memcpy_stod(&table)?, s.memcpy_stod(&[shapes.len() as i32])?);
        let mut failures = vec![];
        let js: Vec<i32> = (0..=drafts as i32).chain([-1, drafts as i32 + 1]).collect();
        for &j in &js {
            for (b, h) in bufs.iter_mut().zip(&host) {
                s.memcpy_htod(h, b)?;
            }
            let dj = s.memcpy_stod(&[j])?;
            unsafe { s.launch_builder(f).arg(&dj).arg(&dtable).arg(&dcount).launch(cfg(k.grid, k.block, 0))? };
            for (i, ((b, h), &(bytes, stride))) in bufs.iter().zip(&host).zip(&shapes).enumerate() {
                let got = s.memcpy_dtov(b)?;
                let mut want = h.clone();
                if (0..=drafts as i32).contains(&j) {
                    let from = (j as usize + 1) * stride;
                    want.copy_within(from..from + bytes, 0);
                }
                if let Some(at) = got.iter().zip(&want).position(|(a, b)| a != b) {
                    failures.push(format!("j {j}, copy {i} ({bytes} bytes): first differing byte {at}"));
                }
            }
        }
        let err = if failures.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("state_select", format!("k {drafts}, j in {js:?}, {} copies of 16 B to 3 MiB with tails and padding: {}", shapes.len(),
            if failures.is_empty() { "bit for bit, nothing else written".to_string() } else { failures.join("; ") }), err, None, 0.0);
        Ok(())
    }
}
