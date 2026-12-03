//! Host-side handoff for the disk PLE boundary in split verification.
use crate::load_plan::{PleReader, PleTable};
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleStep {
    pub request_epoch: u64,
    pub sequence: u64,
}

struct Job {
    rows: Vec<u64>,
    staging: Vec<u8>,
}

/// Reuse one reader on a dedicated CPU thread. The caller owns CUDA and the pinned upload slot.
pub struct PleWorker {
    requests: Option<mpsc::SyncSender<Job>>,
    results: mpsc::Receiver<Result<Vec<u8>>>,
    thread: Option<JoinHandle<()>>,
    in_flight: bool,
    backend: &'static str,
}

/// A single outstanding gather. Dropping the ticket drains the worker before another step can
/// submit, even when the request is cancelled before it reaches the upload.
#[must_use]
pub struct PendingPle<'a> {
    worker: &'a mut PleWorker,
    step: PleStep,
}

impl PleWorker {
    pub fn new(checkpoint: Arc<Checkpoint>, table: PleTable, reader: PleReader) -> Result<Self> {
        let backend = reader.backend();
        let (requests, jobs) = mpsc::sync_channel::<Job>(1);
        let (completed, results) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("sparkforge-ple".into())
            .spawn(move || {
                let mut reader = reader;
                while let Ok(Job { rows, mut staging }) = jobs.recv() {
                    let result = reader
                        .gather(&table, &checkpoint, &rows, &mut staging)
                        .map(|()| staging);
                    if completed.send(result).is_err() {
                        break;
                    }
                }
            })
            .context("starting the PLE gather worker")?;
        Ok(Self {
            requests: Some(requests),
            results,
            thread: Some(thread),
            in_flight: false,
            backend,
        })
    }

    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// Submit after the row-ID mailbox is ready. The worker takes ownership of the row IDs
    /// and exactly-sized host staging buffer, so it can run while the GPU executes layer 0.
    pub fn submit(
        &mut self,
        step: PleStep,
        rows: Vec<u64>,
        staging: Vec<u8>,
    ) -> Result<PendingPle<'_>> {
        ensure!(!self.in_flight, "a PLE gather is already in flight");
        self.requests
            .as_ref()
            .context("PLE worker is closed")?
            .send(Job { rows, staging })
            .map_err(|_| anyhow::anyhow!("PLE worker disconnected"))?;
        self.in_flight = true;
        Ok(PendingPle { worker: self, step })
    }

    fn receive(&mut self) -> Result<Vec<u8>> {
        let result = self
            .results
            .recv()
            .context("PLE worker exited before returning its result");
        self.in_flight = false;
        result?
    }
}

impl PendingPle<'_> {
    /// Return the step identity and the planar rows. The CUDA owner may then stage and upload them.
    pub fn wait(self) -> Result<(PleStep, Vec<u8>)> {
        Ok((self.step, self.worker.receive()?))
    }
}

impl Drop for PendingPle<'_> {
    fn drop(&mut self) {
        if self.worker.in_flight {
            let _ = self.worker.receive();
        }
    }
}

impl Drop for PleWorker {
    fn drop(&mut self) {
        drop(self.requests.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
