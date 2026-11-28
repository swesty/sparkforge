//! The host's record of a `forward::Runtime`'s device-side position and token, and of how much of
//! its KV cache is known to be whole, checked before every launch. Host only (no CUDA), so
//! `cargo test` covers it.
//!
//! The device advances its own position (`argmax_advance` increments it), so the host copy is only
//! trustworthy while every enqueued operation has finished cleanly. A step, prefill or `set` that
//! fails after it began may or may not have changed the device, so the cursor goes stale and refuses
//! every step and prefill until the host sets the position and token again. A failed step or prefill
//! may also have written part of the cache from its first position on, so those positions are no
//! longer whole: until a prefill rewrites them, `set` refuses any position past the whole prefix.
use anyhow::{ensure, Result};
use std::ops::Range;

#[derive(Debug, Clone)]
pub struct Cursor {
    capacity: usize,
    pos: usize,
    /// The next step's token was set by the host (and checked against the embedding rows), not
    /// written by the previous step's `argmax_advance`.
    host_token: bool,
    /// An operation began and did not finish cleanly: the device position is unknown.
    stale: bool,
    /// Cache positions `0..whole` hold what the operations that wrote them computed (or what the
    /// caller put there); a failed operation may have half written the positions from here on.
    whole: usize,
    /// The positions the operation in progress writes, if it fails.
    writing: Range<usize>,
}

impl Cursor {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, pos: 0, host_token: false, stale: false, whole: capacity, writing: 0..0 }
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The position the next step decodes at.
    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn stale(&self) -> bool {
        self.stale
    }
    /// The cache positions known to be whole, counting the operation in progress as failed.
    pub fn whole(&self) -> usize {
        if self.stale && !self.writing.is_empty() { self.whole.min(self.writing.start) } else { self.whole }
    }

    /// Checks `pos` and `token` before the host writes them to the device: within the cache, with an
    /// embedding row, and with every position the step at `pos` attends (`0..pos`) whole.
    pub fn check_set(&self, pos: usize, token: usize, embed_rows: usize) -> Result<()> {
        ensure!(pos < self.capacity, "position {pos} is past the cache capacity {}", self.capacity);
        ensure!(token < embed_rows, "token {token} is past the {embed_rows} embedding rows");
        let whole = self.whole();
        ensure!(pos <= whole, "cache positions from {whole} on may hold a failed step's or prefill's partial writes; prefill from position {whole} at most before setting position {pos}");
        Ok(())
    }
    /// The host wrote the position and token to the device.
    pub fn set(&mut self, pos: usize) {
        self.whole = self.whole();
        self.pos = pos;
        self.host_token = true;
        self.stale = false;
        self.writing = 0..0;
    }

    /// Fails if an operation began and did not finish: the device position, and the cache it
    /// wrote, are unknown until the host sets them again.
    pub fn check_fresh(&self) -> Result<()> {
        ensure!(!self.stale, "a previous step, prefill or set failed after it began, so the device position is unknown; set the position and token first");
        Ok(())
    }

    /// Checks a prefill of positions `start..end` can run: fresh, within the cache, and attending
    /// only whole positions (`0..start`).
    pub fn check_prefill(&self, start: usize, end: usize) -> Result<()> {
        self.check_fresh()?;
        ensure!(start < end && end <= self.capacity, "positions {start}..{end} are past the cache capacity {}", self.capacity);
        ensure!(start <= self.whole, "cache positions from {} on may hold a failed step's or prefill's partial writes; prefill from there first", self.whole);
        Ok(())
    }

    /// Checks a step can run: the last operation finished, the position is within the cache and
    /// attends only whole positions, and, when the token comes from the previous step's
    /// `argmax_advance` (any vocabulary index), every token has an embedding row.
    pub fn check_step(&self, embed_rows: usize, vocab: usize) -> Result<()> {
        self.check_fresh()?;
        ensure!(self.pos < self.capacity, "position {} is past the cache capacity {}", self.pos, self.capacity);
        ensure!(self.pos <= self.whole, "position {} attends cache positions from {} on, which may hold a failed operation's partial writes", self.pos, self.whole);
        ensure!(self.host_token || embed_rows >= vocab,
            "a step after a step looks up a greedy token from the whole vocabulary, but only {embed_rows} of {vocab} embedding rows are on the GPU; set the token first");
        Ok(())
    }

    /// Launches that change the device position, and write cache positions `writing` (empty for
    /// `set`), are about to begin.
    pub fn begin(&mut self, writing: Range<usize>) {
        // A failed operation before this one (still recorded in `writing`) may have damaged the
        // cache: keep that truncation before recording the new range.
        self.whole = self.whole();
        self.stale = true;
        self.writing = writing;
    }
    /// They finished, leaving the device at `pos` with a token from `argmax_advance`. Positions they
    /// wrote that continue the whole prefix extend it.
    pub fn finish_at(&mut self, pos: usize) {
        if self.writing.start <= self.whole {
            self.whole = self.whole.max(self.writing.end);
        }
        self.pos = pos;
        self.host_token = false;
        self.stale = false;
        self.writing = 0..0;
    }
    /// A cache write outside a step or prefill (a reset) failed partway: positions from `from` on
    /// may be half written. The device position is unchanged.
    pub fn lose_cache(&mut self, from: usize) {
        self.whole = self.whole.min(from);
    }
    /// Every cache position was reset (zeroed): all are whole again.
    pub fn reset_cache(&mut self) {
        self.whole = self.capacity;
    }
}
