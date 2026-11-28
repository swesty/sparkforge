//! `cursor::Cursor`, the host's record of a runtime's device position.
use sparkforge::cursor::Cursor;

#[test]
fn a_step_that_fails_after_it_began_refuses_reuse_until_set() {
    let mut c = Cursor::new(4);
    c.check_set(3, 9, 10).unwrap();
    c.set(3);
    c.check_step(10, 100).unwrap();
    // The last slot's step launched `argmax_advance`, then its readback failed: the device may be
    // at capacity while the host still says 3.
    c.begin();
    let e = c.check_step(10, 100).unwrap_err().to_string();
    assert!(e.contains("device position is unknown"), "{e}");
    assert_eq!(c.pos(), 3);
    c.set(2);
    c.check_step(10, 100).unwrap();
    // A clean step advances the host, and the next token is the device's greedy one.
    c.begin();
    c.finish_at(3);
    assert!(!c.stale());
    assert!(c.check_step(10, 100).unwrap_err().to_string().contains("embedding rows"), "only 10 of 100 rows");
    c.check_step(100, 100).unwrap();
    c.finish_at(4);
    assert!(c.check_step(100, 100).unwrap_err().to_string().contains("past the cache capacity"));
    assert!(c.check_set(4, 0, 100).is_err() && c.check_set(0, 100, 100).is_err());
}

#[test]
fn a_set_or_prefill_that_fails_partway_blocks_the_next_step_and_prefill() {
    // `Runtime::set` marks the cursor before its first device write: the position copy lands at the
    // last slot, then the token copy fails.
    let mut c = Cursor::new(8);
    c.begin();
    assert!(c.check_step(100, 100).is_err(), "a step after the failed set");
    assert!(c.check_fresh().is_err(), "a prefill after the failed set");
    // A prefill whose second chunk failed: nothing runs again, at any position, until a set.
    let mut c = Cursor::new(8);
    c.check_fresh().unwrap();
    c.begin();
    assert!(c.check_fresh().unwrap_err().to_string().contains("unknown"));
    c.set(0);
    c.check_fresh().unwrap();
    c.check_step(100, 100).unwrap();
}
