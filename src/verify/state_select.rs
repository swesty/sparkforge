//! The round's rollback copy (OpenSpec change `add-mtp-speculative-decoding`, task 3.5; design D3):
//! `state_select` bit for bit, for every j in 0..k and for out-of-range j, over a table of copies
//! shaped like the engine's (a conv block, a PLE history block, one chunk like the count of kept rows, a
//! block of several MB, and a size that leaves a tail after the unrolled loop), with every byte outside the destinations unchanged; and
//! the verify pass's PLE save (task 4.2), `ple_history_save`, into each of k + 1 history blocks.
use super::{cfg, kernel, time_us, Ctx};
use crate::codegen::STATE_SELECT_COPY_BYTES;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{DevicePtr, PushKernelArg};

impl Ctx<'_> {
    pub(super) fn state_select(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "state_select") else { return Ok(()) };
        let s = self.e.stream().clone();
        let drafts = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        ensure!(drafts > 0, "state_select without an MTP plan");
        let threads = k.grid[0] as usize * k.block as usize;
        // (bytes, stride): 3 MiB, far past the grid's reach in one pass; one Flash Next GDN conv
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
        drop(bufs);
        // Timed at j = k over the engine's table (`DecodeProgram::select_copies`): the count of kept
        // rows, one conv block per GDN layer and the PLE history block, each with its k + 1 rows after it.
        let (us, bytes, what) = if self.o.bench {
            let h = self.p.model.hybrid.as_ref().context("state_select without a hybrid plan")?;
            let gdn = h.schedule.iter().filter(|kind| matches!(kind, crate::config::LayerKind::LinearAttention)).count();
            let ple = crate::codegen::ple_history_bytes(self.p).context("a hybrid plan")? as usize;
            let sizes: Vec<usize> = [16].into_iter().chain((0..gdn).map(|_| h.gdn.conv_state_bytes() as usize)).chain([ple]).collect();
            let mut timed = vec![];
            for &b in &sizes {
                timed.push(s.alloc_zeros::<u8>((drafts + 2) * b)?);
            }
            let table: Vec<u8> = timed.iter().zip(&sizes).flat_map(|(buf, &b)| {
                let base = buf.device_ptr(&s).0;
                [base, base + b as u64, b as u64, b as u64].into_iter().flat_map(u64::to_le_bytes)
            }).collect();
            let (dtable, dcount, dj) = (s.memcpy_stod(&table)?, s.memcpy_stod(&[sizes.len() as i32])?, s.memcpy_stod(&[drafts as i32])?);
            let us = time_us(&s, 50, |_| {
                unsafe { s.launch_builder(f).arg(&dj).arg(&dtable).arg(&dcount).launch(cfg(k.grid, k.block, 0))? };
                Ok(())
            })?;
            let total: usize = sizes.iter().sum();
            (Some(us), 2.0 * total as f64, format!("; timed at j {drafts} over the count, {gdn} GDN layers' conv blocks and the PLE block ({:.1} MB copied)", total as f64 / 1e6))
        } else { (None, 0.0, String::new()) };
        let err = if failures.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("state_select", format!("k {drafts}, j in {js:?}, {} copies of 16 B to 3 MiB with tails and padding: {}{what}", shapes.len(),
            if failures.is_empty() { "bit for bit, nothing else written".to_string() } else { failures.join("; ") }), err, us, bytes);
        Ok(())
    }

    /// `ple_history_save` copies the whole ring into block i, bit for bit, for every verify row i,
    /// and writes nothing else: the blocks around it and the ring keep their bytes.
    pub(super) fn ple_history_save(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "ple_history_save") else { return Ok(()) };
        let s = self.e.stream().clone();
        let bytes = crate::codegen::ple_history_bytes(self.p).context("ple_history_save without a hybrid plan")? as usize;
        let rows = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize + 1);
        ensure!(rows > 0, "ple_history_save without an MTP plan");
        let ring: Vec<u8> = (0..bytes).map(|_| self.rng.next_u64() as u8).collect();
        let blocks: Vec<u8> = (0..rows * bytes).map(|_| self.rng.next_u64() as u8).collect();
        let dring = s.memcpy_stod(&ring)?;
        let mut failures = vec![];
        for i in 0..rows {
            let mut dblocks = s.memcpy_stod(&blocks)?;
            {
                let mut block = dblocks.slice_mut(i * bytes..(i + 1) * bytes);
                unsafe { s.launch_builder(f).arg(&dring).arg(&mut block).launch(cfg(k.grid, k.block, 0))? };
            }
            let got = s.memcpy_dtov(&dblocks)?;
            let mut want = blocks.clone();
            want[i * bytes..(i + 1) * bytes].copy_from_slice(&ring);
            if let Some(at) = got.iter().zip(&want).position(|(a, b)| a != b) {
                failures.push(format!("block {i}: first differing byte {at}"));
            }
            if s.memcpy_dtov(&dring)? != ring {
                failures.push(format!("block {i}: the ring changed"));
            }
        }
        let us = if self.o.bench {
            let mut dblocks = s.memcpy_stod(&blocks)?;
            Some(time_us(&s, 200, |_| {
                let mut block = dblocks.slice_mut(0..bytes);
                unsafe { s.launch_builder(f).arg(&dring).arg(&mut block).launch(cfg(k.grid, k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        let err = if failures.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("ple_history_save", format!("{bytes} B ring into each of {rows} blocks: {}",
            if failures.is_empty() { "bit for bit, nothing else written".to_string() } else { failures.join("; ") }), err, us, 2.0 * bytes as f64);
        Ok(())
    }
}
