//! Buffered, bounded reads from already-open checkpoint descriptors.
use crate::load_plan::{PleReader, PleTable};
use crate::weights::Checkpoint;
use anyhow::{bail, ensure, Context, Result};
use io_uring::{opcode, types, IoUring};
use std::io;
use std::os::fd::AsRawFd;

pub(crate) struct Reader {
    ring: Option<IoUring>,
    depth: usize,
    scratch: Vec<u8>,
}

impl Reader {
    pub(crate) fn new(depth: u32) -> io::Result<Self> {
        Ok(Self { ring: Some(IoUring::new(depth.next_power_of_two())?), depth: depth as usize, scratch: Vec::new() })
    }

    pub(crate) fn gather(&mut self, table: &PleTable, ck: &Checkpoint, rows: &[u64], out: &mut [u8]) -> Result<()> {
        let bytes = rows.len().checked_mul(table.bytes_per_row()).context("PLE gather size overflows")?;
        ensure!(out.len() == bytes, "gathering {} PLE rows needs {bytes} bytes, got {}", rows.len(), out.len());
        for &row in rows {
            ensure!(row < table.rows(), "PLE row {row} is outside the table's {} rows", table.rows());
        }
        if rows.is_empty() {
            return Ok(());
        }

        // Iterate output regions in planar order. Keep each decode-sized gather in one batch.
        let reads = table.row_bytes.iter().enumerate().flat_map(|(part, &width)| {
            rows.iter().map(move |&row| (part, width, row))
        });
        let mut reads = reads.peekable();
        let mut batch = Vec::with_capacity(self.depth);
        let mut output = 0;
        while reads.peek().is_some() {
            batch.clear();
            let mut size = 0usize;
            for (part, len, row) in reads.by_ref().take(self.depth) {
                let shard = (row / table.rows_per_shard as u64) as usize;
                let index = row % table.rows_per_shard as u64;
                let tensor = &ck.tensors[&table.shards[shard][part]];
                let (file, offset) = ck.batch_range(tensor, index * len as u64, len)?;
                batch.push((tensor.shard, file.as_raw_fd(), offset, u32::try_from(len)?, size));
                size = size.checked_add(len).context("PLE batch size overflows")?;
            }

            // Sorting only the shard IDs keeps request and output order intact.
            let mut shards = batch.iter().map(|r| r.0).collect::<Vec<_>>();
            shards.sort_unstable();
            shards.dedup();
            for &shard in &shards {
                ck.check_batch_shard(shard)?;
            }
            ensure!(size as u64 <= PleReader::WORKSPACE_BYTES / 2, "PLE batch exceeds its staging budget");
            self.scratch.resize(size, 0);
            let mut ring = self.ring.take().context("PLE io_uring reader failed while waiting for a previous batch")?;
            {
                let mut queue = ring.submission();
                for (index, &(_, fd, offset, len, start)) in batch.iter().enumerate() {
                    let entry = opcode::Read::new(types::Fd(fd), self.scratch[start..].as_mut_ptr(), len)
                        .offset(offset).build().user_data(index as u64);
                    // SAFETY: each entry writes a disjoint initialized range in scratch. The
                    // buffer cannot move until all CQEs arrive, or is leaked if waiting fails.
                    unsafe { queue.push(&entry) }.map_err(|_| anyhow::anyhow!("PLE submission queue is full"))?;
                }
            }
            loop {
                match ring.submit_and_wait(batch.len()) {
                    Ok(_) => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        // The error does not establish which reads are still in flight. Retire
                        // the ring and keep this bounded allocation alive for kernel completion.
                        std::mem::forget(std::mem::take(&mut self.scratch));
                        return Err(err).context("submitting or waiting for PLE io_uring reads");
                    }
                }
            }

            let mut completions = ring.completion();
            if completions.len() != batch.len() {
                std::mem::forget(std::mem::take(&mut self.scratch));
                bail!("PLE io_uring returned {} completions for {} reads", completions.len(), batch.len());
            }
            let mut error = None;
            for completion in &mut completions {
                let (shard, _, offset, len, _) = batch[completion.user_data() as usize];
                let result = completion.result();
                if result != len as i32 && error.is_none() {
                    let path = ck.shards[shard].path.display();
                    error = Some(if result < 0 {
                        anyhow::anyhow!("reading {len} PLE bytes at {offset} in {path}: {}", io::Error::from_raw_os_error(-result))
                    } else {
                        anyhow::anyhow!("short PLE read at {offset} in {path}: got {result} of {len} bytes")
                    });
                }
            }
            drop(completions);
            self.ring = Some(ring);
            if let Some(error) = error {
                return Err(error);
            }
            for shard in shards {
                ck.check_batch_shard(shard)?;
            }
            out[output..output + size].copy_from_slice(&self.scratch);
            output += size;
        }
        Ok(())
    }
}
