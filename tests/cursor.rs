//! `cursor::Cursor`, the host's record of a runtime's device position and whole cache prefix.
use sparkforge::cursor::Cursor;

#[test]
fn a_step_that_fails_after_it_began_refuses_reuse_until_set() {
    let mut c = Cursor::new(4);
    c.check_set(3, 9, 10).unwrap();
    c.set(3);
    c.check_step(10, 100).unwrap();
    // The last slot's step launched `argmax_advance`, then its readback failed: the device may be
    // at capacity while the host still says 3.
    c.begin(3..4);
    let e = c.check_step(10, 100).unwrap_err().to_string();
    assert!(e.contains("device position is unknown"), "{e}");
    assert_eq!(c.pos(), 3);
    // Position 3 may be half written, so only positions up to 3 can be set again.
    c.set(2);
    c.check_step(10, 100).unwrap();
    // A clean step advances the host, and the next token is the device's greedy one.
    c.begin(2..3);
    c.finish_at(3);
    assert!(!c.stale());
    assert!(c.check_step(10, 100).unwrap_err().to_string().contains("embedding rows"), "only 10 of 100 rows");
    c.check_step(100, 100).unwrap();
    c.begin(3..4);
    c.finish_at(4);
    assert!(c.check_step(100, 100).unwrap_err().to_string().contains("past the cache capacity"));
    assert!(c.check_set(4, 0, 100).is_err() && c.check_set(0, 100, 100).is_err());
}

#[test]
fn a_failed_set_blocks_the_next_step_and_prefill() {
    // `Runtime::set` begins before its first device write; the position copy lands, then the token
    // copy fails. It writes no cache, so the whole prefix is unchanged.
    let mut c = Cursor::new(8);
    c.begin(0..0);
    assert!(c.check_step(100, 100).is_err(), "a step after the failed set");
    assert!(c.check_prefill(0, 4).is_err(), "a prefill after the failed set");
    assert_eq!(c.whole(), 8);
    c.check_set(7, 0, 100).unwrap();
}

#[test]
fn a_failed_prefill_chunk_keeps_decode_off_the_half_written_prefix() {
    // Positions 0..96 were decoded, then a replacement prompt is prefilled from 0 and its second
    // chunk fails after writing part of the cache.
    let mut c = Cursor::new(128);
    c.set(0);
    c.begin(0..96);
    c.finish_at(96);
    assert_eq!(c.whole(), 128);
    c.begin(0..96);
    assert!(c.check_prefill(0, 96).unwrap_err().to_string().contains("unknown"), "nothing runs again without a set");
    assert_eq!(c.whole(), 0, "the failed prefill may have written from position 0 on");
    // Resuming decode at the old position is refused; so is prefilling a later segment.
    assert!(c.check_set(96, 1, 100).unwrap_err().to_string().contains("partial writes"));
    c.check_set(0, 1, 100).unwrap();
    c.set(0);
    assert!(c.check_prefill(48, 96).is_err());
    c.check_step(100, 100).unwrap();
    // `Runtime::set` begins before writing (an empty range), which must not forget the damage.
    let mut r = Cursor::new(128);
    r.begin(0..96);
    r.finish_at(96);
    r.begin(0..96);
    r.check_set(0, 1, 100).unwrap();
    r.begin(0..0);
    r.set(0);
    assert!(r.check_set(96, 1, 100).is_err(), "recovering at 0 doesn't make 0..96 whole");
    r.begin(0..0);
    assert!(r.check_set(96, 1, 100).is_err(), "nor does a set that fails");
    // Prefilling the prompt again from 0 makes the prefix whole, and decode resumes at 96.
    c.check_prefill(0, 96).unwrap();
    c.begin(0..96);
    c.finish_at(96);
    assert_eq!(c.whole(), 96);
    c.check_step(100, 100).unwrap();
    c.check_set(96, 1, 100).unwrap();
    assert!(c.check_set(97, 1, 100).is_err(), "positions past the rewritten prompt may still be half written");
    c.reset_cache();
    c.check_set(127, 1, 100).unwrap();
}
