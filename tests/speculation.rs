//! `generate --mtp`'s decision before any weight is read (spec speculative-decoding): each refusal
//! names its reason, disk PLE turns speculation off with a message, and index sharing follows the
//! flag, then the checkpoint, then on (design D6).
use sparkforge::config::ModelSpec;
use sparkforge::load_plan::PleMode::{Disk, Resident};
use sparkforge::drafter::{BlockShape, DrafterSpec};
use sparkforge::speculation::{check_first_token, choose, choose_block, drafting_option, ple_mode, refuse_benchmarks, Chooser, CountRule, Decode, Drafts::{self, Auto, Fixed}, AUTO_DRAFTS, AUTO_ROUND_MS};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

#[test]
fn drafts_agree_up_to_the_first_other_token_or_the_outputs_end() {
    let of = |next: &[u32]| sparkforge::speculation::agreed(&[5, 6, 7, 8], next);
    assert_eq!(of(&[5, 6, 7, 8]), (4, false));
    assert_eq!(of(&[5, 6, 9, 8]), (2, false));
    assert_eq!(of(&[9, 6, 7, 8]), (0, false));
    // Three tokens before the end: all agree, and the fourth draft is not known to be wrong.
    assert_eq!(of(&[5, 6, 7]), (3, true));
    assert_eq!(of(&[5, 9, 7]), (1, false));
    assert_eq!(of(&[]), (0, true));
}

fn spec_of(text: &str) -> ModelSpec {
    ModelSpec::from_json(text, None).unwrap()
}

fn spec(config: &str) -> ModelSpec {
    spec_of(&std::fs::read_to_string(config).unwrap())
}

fn with_share(value: bool) -> ModelSpec {
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap();
    v["text_config"]["index_share_for_mtp_iteration"] = value.into();
    spec_of(&v.to_string())
}

#[test]
fn flash_next_shares_indices_by_default_as_vllm_does() {
    // Its config does not set `index_share_for_mtp_iteration`; vLLM's `Qwen4ExpTextConfig`
    // defaults it to true (design D6).
    let m = spec(FLASH_NEXT);
    assert_eq!(m.hybrid.as_ref().unwrap().mtp_index_share, None);
    assert_eq!(choose(&m, Some(4), None, None, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: true, draft_head: true });
    // The checkpoint's silence is kept as written, so plan.json does not name the key.
    assert!(!serde_json::to_string(&m).unwrap().contains("mtp_index_share"));
}

#[test]
fn the_flag_turns_index_sharing_off_and_on() {
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), Some(false), None, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: false, draft_head: true });
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), Some(true), None, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: true, draft_head: true });
}

#[test]
fn a_checkpoint_that_sets_index_sharing_decides_unless_the_flag_is_given() {
    let off = with_share(false);
    assert_eq!(off.hybrid.as_ref().unwrap().mtp_index_share, Some(false));
    assert_eq!(choose(&off, Some(2), None, None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: false, draft_head: true });
    assert_eq!(choose(&off, Some(2), Some(true), None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: true, draft_head: true });
    let on = with_share(true);
    assert_eq!(on.hybrid.as_ref().unwrap().mtp_index_share, Some(true));
    assert_eq!(choose(&on, Some(2), None, None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: true, draft_head: true });
    assert_eq!(choose(&on, Some(2), Some(false), None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: false, draft_head: true });
}

#[test]
fn drafts_outside_1_to_4_are_refused_naming_the_range() {
    for k in [0, 5] {
        let e = choose(&spec(FLASH_NEXT), Some(k), None, None, Resident).unwrap_err().to_string();
        assert_eq!(e, format!("--mtp {k} is outside 1..4: the drafts per speculative round"));
    }
}

#[test]
fn a_model_without_an_mtp_layer_is_refused() {
    let e = choose(&spec("configs/llama-3.1-8b.json"), Some(4), None, None, Resident).unwrap_err().to_string();
    assert!(e.ends_with("has no MTP layer, so it cannot draft with --mtp"), "{e}");
}

#[test]
fn disk_ple_turns_speculation_off_and_says_why() {
    let Decode::Plain { reason: Some(r) } = choose(&spec(FLASH_NEXT), Some(4), None, None, Disk).unwrap() else { panic!("expected plain decode") };
    assert!(r.starts_with("speculation is off because the PLE table is on disk"), "{r}");
}

#[test]
fn without_mtp_decode_is_plain_and_index_sharing_is_refused() {
    assert_eq!(choose(&spec(FLASH_NEXT), None, None, None, Disk).unwrap(), Decode::Plain { reason: None });
    assert_eq!(choose(&spec(FLASH_NEXT), None, Some(false), None, Disk).unwrap_err().to_string(), "--mtp-index-share applies with --mtp");
}

/// `--mtp-draft-head` is on unless turned off, and needs `--mtp`.
#[test]
fn drafts_score_with_the_4_bit_head_unless_turned_off() {
    let head = |asked| match choose(&spec(FLASH_NEXT), Some(4), None, asked, Resident).unwrap() {
        Decode::Mtp { draft_head, .. } => draft_head,
        d => panic!("{d:?}"),
    };
    assert_eq!([None, Some(true), Some(false)].map(head), [true, true, false]);
    assert_eq!(choose(&spec(FLASH_NEXT), None, None, Some(true), Disk).unwrap_err().to_string(), "--mtp-draft-head applies with --mtp or --drafter");
}

/// A model that can have the 4-bit copy gets it; one that cannot keeps its plan and says why.
#[test]
fn a_model_that_cannot_have_the_copy_keeps_the_full_head() {
    use sparkforge::plan::{build, PlanOpts};
    use sparkforge::speculation::with_draft_head;
    let plan = |m: &ModelSpec, mtp| build(m, &sparkforge::target::GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp });
    let (copied, why) = with_draft_head(plan(&spec(FLASH_NEXT), Some(4)), &[]);
    assert!(copied.draft_head().is_some() && why.is_none(), "{why:?}");
    let mut tied = spec(FLASH_NEXT);
    tied.tie_embeddings = true;
    let before = plan(&tied, Some(4));
    let (kept, why) = with_draft_head(before.clone(), &[]);
    assert_eq!(serde_json::to_value(&kept).unwrap(), serde_json::to_value(&before).unwrap());
    let why = why.unwrap();
    assert!(why.starts_with("drafts score with the full lm_head: ") && why.contains("ties it to the embedding"), "{why}");
}

/// `--mtp` refuses `--check` and the benchmarks before the checkpoint is opened, so `--mtp 4
/// --ple disk --bench-prefill 4096` cannot fall back to timing plain decode.
#[test]
fn drafting_refuses_checks_and_benchmarks_even_when_speculation_would_turn_off() {
    for option in ["--mtp", "--drafter"] {
        for (check, ctx, prefill) in [(1, vec![], vec![]), (0, vec![4096], vec![]), (0, vec![], vec![4096])] {
            let e = refuse_benchmarks(Some(option), check, &ctx, &prefill).unwrap_err().to_string();
            assert!(e.starts_with(&format!("{option} decodes text without reference checks or benchmarks")), "{e}");
            refuse_benchmarks(None, check, &ctx, &prefill).unwrap();
        }
        refuse_benchmarks(Some(option), 0, &[], &[]).unwrap();
    }
}

#[test]
fn only_one_option_may_choose_what_drafts() {
    assert_eq!([(false, false), (true, false), (false, true)].map(|(m, d)| drafting_option(m, d).unwrap()), [None, Some("--mtp"), Some("--drafter")]);
    let e = drafting_option(true, true).unwrap_err().to_string();
    assert!(e.contains("--mtp") && e.contains("--drafter"), "{e}");
}

fn drafter() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-dflash2.json").unwrap()).unwrap()
}

/// The block is as trained unless told otherwise, and its drafts are chosen every round where it has the 8 rows for that.
#[test]
fn a_block_is_as_trained_and_its_drafts_are_chosen_unless_told_otherwise() {
    let (m, d) = (spec(FLASH_NEXT), DrafterSpec::from_json(&drafter().to_string()).unwrap());
    let shape = |drafts, rows| match choose_block(&m, &d, drafts, rows, None, Resident)? {
        Decode::Block { shape: BlockShape { rows, drafts }, auto, draft_head: true } => anyhow::Ok((if auto { Auto } else { Fixed(drafts) }, rows)),
        other => panic!("{other:?}"),
    };
    for (asked, want) in [((None, None), (Auto, 8)), ((Some(Auto), None), (Auto, 8)), ((Some(Auto), Some(8)), (Auto, 8)), ((None, Some(8)), (Auto, 8)),
                          ((Some(Fixed(3)), None), (Fixed(3), 8)), ((Some(Fixed(7)), None), (Fixed(7), 8)), ((None, Some(6)), (Fixed(5), 6)), ((None, Some(7)), (Fixed(5), 7)),
                          ((None, Some(4)), (Fixed(3), 4)), ((Some(Fixed(3)), Some(4)), (Fixed(3), 4))] {
        assert_eq!(shape(asked.0, asked.1).unwrap(), want, "{asked:?}");
    }
    for asked in [(Some(Fixed(0)), None), (Some(Fixed(8)), None), (Some(Fixed(4)), Some(4)), (None, Some(9)), (Some(Auto), Some(9)), (None, Some(1)), (None, Some(0)), (Some(Fixed(u32::MAX)), None)] {
        let e = format!("{:#}", shape(asked.0, asked.1).unwrap_err());
        assert!(e.starts_with("--drafts and --drafter-block"), "{asked:?}: {e}");
    }
    for rows in [2, 6, 7] {
        let e = shape(Some(Auto), Some(rows)).unwrap_err().to_string();
        assert!(e.contains("--drafts auto needs a block of 8 rows") && e.contains(&format!("--drafter-block {rows}")), "{e}");
    }
    assert_eq!(("auto".parse(), "4".parse()), (Ok(Auto), Ok(Fixed(4))));
    for bad in ["", "Auto", "-1", "2,4"] {
        assert!(bad.parse::<Drafts>().unwrap_err().contains("auto or a number"), "{bad}");
    }
    assert!(matches!(choose_block(&m, &d, None, None, Some(false), Resident).unwrap(), Decode::Block { draft_head: false, .. }));
}

/// Spec scenarios of "The draft count can follow the drafter's confidence".
#[test]
fn a_rounds_drafts_follow_the_confidence_and_the_budget() {
    let pick = |confidence: [f32; 7], left| CountRule::new().pick(&confidence, left);
    assert_eq!(pick([10.0; 7], 300), 7);
    assert_eq!(pick([-5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], 300), 2, "nothing after a rejected draft counts");
    assert_eq!(pick([10.0, 10.0, 10.0, 10.0, -5.0, 10.0, 10.0], 300), 4);
    // The smallest count that can spend the budget, whatever the confidence.
    for (left, most) in [(1, 2), (2, 2), (3, 2), (4, 4), (5, 4), (6, 6), (7, 6), (8, 7), (9, 7)] {
        assert_eq!(pick([10.0; 7], left), most, "{left} tokens left");
        assert_eq!(pick([-5.0; 7], left), 2, "{left} tokens left");
    }
    // A run that emits faster asks more of each ms.
    let unsure = [2.0, 1.5, 1.0, 1.0, 0.5, 0.5, 0.5];
    let after = |drafts, emitted| {
        let mut rule = CountRule::new();
        for _ in 0..200 { rule.saw(drafts, emitted); }
        rule.pick(&unsure, 300)
    };
    assert!(after(7, 8) < after(7, 1), "{} and {}", after(7, 8), after(7, 1));
    assert!(AUTO_DRAFTS.is_sorted() && AUTO_ROUND_MS.is_sorted());
}

/// A plan without one of the rule's counts has no graph for it, and a shorter block fewer confidences than the rule reads.
#[test]
fn the_rule_needs_every_count_it_picks_from() {
    for counts in [&[2, 4][..], &[2, 4, 6], &[4, 6, 7], &[]] {
        let error = CountRule::for_counts(counts).err().unwrap().to_string();
        assert!(error.contains("picks from [2, 4, 6, 7] drafts") && error.contains(&format!("{counts:?}")), "{error}");
    }
    for counts in [&AUTO_DRAFTS[..], &[2, 3, 4, 5, 6, 7]] {
        assert_eq!(CountRule::for_counts(counts).unwrap().pick(&[10.0; 7], 300), 7);
    }
}

/// On recorded scores the rule picks the counts that the offline replay of the design picks with the same numbers
/// (sparkforge-probes `SHA-1545-draft-scores/rule-fixture.py`): each round's confidences, budget left, count and tokens emitted.
#[test]
fn the_rule_picks_what_the_replay_picked() {
    let prompts: std::collections::BTreeMap<String, Vec<(Vec<f32>, usize, u32, usize)>> = serde_json::from_str(include_str!("golden/draft_counts.json")).unwrap();
    assert_eq!(prompts.len(), 3);
    let mut used = std::collections::BTreeSet::new();
    for (name, rounds) in &prompts {
        let mut rule = CountRule::new();
        for (i, (confidence, left, drafts, emitted)) in rounds.iter().enumerate() {
            assert_eq!(rule.pick(confidence, *left), *drafts, "{name}, round {}", i + 1);
            rule.saw(*drafts, *emitted);
            used.insert(*drafts);
        }
        assert_eq!(rounds.iter().map(|r| r.3).sum::<usize>(), 383, "{name}");
    }
    assert_eq!(used.into_iter().collect::<Vec<_>>(), AUTO_DRAFTS);
}

#[test]
fn a_drafter_needs_its_target_and_a_resident_table() {
    let d = DrafterSpec::from_json(&drafter().to_string()).unwrap();
    let Decode::Plain { reason: Some(r) } = choose_block(&spec(FLASH_NEXT), &d, None, None, None, Disk).unwrap() else { panic!("expected plain decode") };
    assert!(r.starts_with("speculation is off because the PLE table is on disk"), "{r}");
    // Refused whatever the PLE mode.
    for ple in [Disk, Resident] {
        let e = format!("{:#}", choose_block(&spec("configs/llama-3.1-8b.json"), &d, None, None, None, ple).unwrap_err());
        assert!(e.contains("2560") && e.contains("4096"), "{e}");
    }
}

#[test]
fn the_ple_mode_defaults_to_resident_when_drafting_and_disk_without() {
    assert_eq!(ple_mode(Some("--mtp"), None), Resident);
    assert_eq!(ple_mode(Some("--drafter"), None), Resident);
    assert_eq!(ple_mode(None, None), Disk);
    assert_eq!(ple_mode(Some("--mtp"), Some(Disk)), Disk);
    // Plain decode may keep the table resident (SHA-1458): its prompt chunks copy rows on the device.
    assert_eq!(ple_mode(None, Some(Resident)), Resident);
}

// Task 5.3: the host loop over rounds (design D8; spec speculative-decoding, "A round runs from
// one captured graph" and "A speculative run reports throughput and acceptance"), on a host model
// of the accept kernel's `finish` in place of the device.
mod rounds {
    use sparkforge::engine::round::ROUND_BATCH;
    use sparkforge::speculation::{batch_rounds, run_chosen_rounds, run_rounds, Batch, ChosenRounds, Chooser, Outcome, Rounds, SpecReport};

    const K: u32 = 4;
    const VOCAB: u32 = 1000;

    /// The device as `accept_ns::finish` leaves it: each round takes the next scripted (j, tokens
    /// the round produced), emits up to the budget and through the first stop token, and does
    /// nothing once finished.
    struct Device {
        script: std::vec::IntoIter<(usize, Vec<i32>)>,
        stops: Vec<i32>,
        remaining: i32,
        finished: bool,
        counters: Vec<u64>,
        rounds: u64,
        batches: Vec<u32>,
    }

    impl Device {
        fn new(budget: i32, stops: &[i32], script: Vec<(usize, Vec<i32>)>) -> Self {
            Self { script: script.into_iter(), stops: stops.to_vec(), remaining: budget, finished: budget <= 0,
                counters: vec![0; K as usize], rounds: 0, batches: vec![] }
        }
    }

    impl Rounds for Device {
        fn batch(&mut self, n: u32) -> anyhow::Result<Batch> {
            self.batches.push(n);
            let stride = K as usize + 2;
            let mut ring = vec![0i32; ROUND_BATCH as usize * stride];
            let mut slot = 0;
            for _ in 0..n {
                if self.finished {
                    continue;
                }
                let (j, e) = self.script.next().expect("the script ran out");
                assert_eq!(e.len(), j + 1);
                let (mut emitted, mut stop) = (0, false);
                for &t in &e {
                    if emitted >= self.remaining || stop {
                        break;
                    }
                    stop |= self.stops.contains(&t);
                    ring[slot * stride + 1 + emitted as usize] = t;
                    emitted += 1;
                }
                ring[slot * stride] = emitted;
                slot += 1;
                self.remaining -= emitted;
                self.finished = stop || self.remaining <= 0;
                for c in &mut self.counters[..j] {
                    *c += 1;
                }
                self.rounds += 1;
            }
            Ok(Batch { ring, slots: slot, finished: self.finished })
        }

        fn counters(&mut self) -> anyhow::Result<(Vec<u64>, u64)> {
            Ok((self.counters.clone(), self.rounds))
        }
    }

    #[test]
    fn a_batch_never_replays_past_what_the_budget_could_need() {
        assert_eq!(batch_rounds(100, K), ROUND_BATCH);
        assert_eq!(batch_rounds(40, K), 8);
        assert_eq!(batch_rounds(10, K), 2);
        assert_eq!(batch_rounds(2, K), 1);
        assert_eq!(batch_rounds(0, K), 1);
        assert_eq!(batch_rounds(7, 1), 4);
    }

    /// Spec scenario "Budget ends inside a round": a budget of 10, 8 emitted by two rounds of 3
    /// accepted drafts, and a third round that would accept all 4 emits 2 and finishes at 10.
    #[test]
    fn the_budget_ends_inside_a_round() {
        let script = vec![(3, vec![1, 2, 3, 4]), (3, vec![5, 6, 7, 8]), (4, vec![9, 10, 11, 12, 13])];
        let mut dev = Device::new(10, &[], script);
        let out = run_rounds(&mut dev, K, 10, VOCAB, &[]).unwrap();
        assert_eq!(out.tokens, (1..=10).collect::<Vec<u32>>());
        assert_eq!((out.rounds, out.replays), (3, 3), "no round replayed past the budget");
        assert_eq!(dev.batches, [2, 1]);
        assert_eq!(out.accepted, [3, 3, 3, 1]);
        assert_eq!(out.accepted_by_round, [3, 3, 4], "the last round accepted 4 drafts, though the budget let it emit 2 tokens");
    }

    /// Spec scenario "Stop token inside a round": the round's second token is a stop token, so
    /// the run emits through it and finishes; the batch's later rounds replay and emit nothing.
    #[test]
    fn a_stop_token_inside_the_accepted_tokens_ends_the_run() {
        let script = vec![(4, vec![1, 2, 3, 4, 5]), (3, vec![6, 99, 7, 8])];
        let mut dev = Device::new(100, &[99], script);
        let out = run_rounds(&mut dev, K, 100, VOCAB, &[99]).unwrap();
        assert_eq!(out.tokens, [1, 2, 3, 4, 5, 6, 99]);
        assert_eq!((out.rounds, out.replays), (2, 8));
        assert_eq!(out.accepted, [2, 2, 2, 1], "the accept kernel counts the round's j whatever it emits");
        assert_eq!(out.accepted_by_round, [4, 3]);
    }

    #[test]
    fn a_ring_that_does_not_add_up_is_refused() {
        struct Bad(Batch);
        impl Rounds for Bad {
            fn batch(&mut self, _: u32) -> anyhow::Result<Batch> { Ok(self.0.clone()) }
            fn counters(&mut self) -> anyhow::Result<(Vec<u64>, u64)> { Ok((vec![0; 4], 1)) }
        }
        let ring = |count: i32, token: i32| { let mut r = vec![0; 6 * 8]; r[0] = count; r[1] = token; r };
        for (batch, want) in [
            (Batch { ring: ring(6, 1), slots: 1, finished: true }, "outside 1..=5"),
            // An occupied slot with no tokens would never use up the budget.
            (Batch { ring: ring(0, 1), slots: 1, finished: false }, "outside 1..=5"),
            // Finished after 1 of 100 tokens, and token 1 is no stop token.
            (Batch { ring: ring(1, 1), slots: 1, finished: true }, "after 1 of 100 tokens the device finished the run, but the budget is not spent"),
            (Batch { ring: ring(1, 5000), slots: 1, finished: true }, "past the vocabulary"),
            (Batch { ring: ring(1, 1), slots: 0, finished: false }, "emitted nothing"),
        ] {
            let e = run_rounds(&mut Bad(batch), K, 100, VOCAB, &[]).unwrap_err().to_string();
            assert!(e.contains(want), "{e}");
        }
        // The same early finish through a stop token is the run's end.
        let out = run_rounds(&mut Bad(Batch { ring: ring(1, 7), slots: 1, finished: true }), K, 100, VOCAB, &[7]).unwrap();
        assert_eq!(out.tokens, [7]);
        // A stop token before the last emitted token means the device emitted past it.
        let mut r = vec![0; 6 * 8];
        r[..3].copy_from_slice(&[2, 7, 8]);
        let e = run_rounds(&mut Bad(Batch { ring: r, slots: 1, finished: true }), K, 100, VOCAB, &[7]).unwrap_err().to_string();
        assert!(e.contains("past stop token 7"), "{e}");
        // Two rounds in the ring (tokens 1, then stop token 7) against the device's count of 1.
        let mut r = vec![0; 6 * 8];
        r[..2].copy_from_slice(&[1, 1]);
        r[6..8].copy_from_slice(&[1, 7]);
        let e = run_rounds(&mut Bad(Batch { ring: r, slots: 2, finished: true }), K, 100, VOCAB, &[7]).unwrap_err().to_string();
        assert!(e.contains("counted 1 rounds"), "{e}");
    }

    /// A device whose every batch is `batch` and whose counters are `counters` over `rounds`.
    struct Fixed(Batch, Vec<u64>, u64);
    impl Rounds for Fixed {
        fn batch(&mut self, _: u32) -> anyhow::Result<Batch> { Ok(self.0.clone()) }
        fn counters(&mut self) -> anyhow::Result<(Vec<u64>, u64)> { Ok((self.1.clone(), self.2)) }
    }

    /// One slot per entry of `slots` (its tokens), in a ring of 8 slots of K + 2 ints.
    fn ring_of(slots: &[&[i32]]) -> Vec<i32> {
        let mut r = vec![0; 8 * (K as usize + 2)];
        for (i, t) in slots.iter().enumerate() {
            r[i * (K as usize + 2)] = t.len() as i32;
            r[i * (K as usize + 2) + 1..][..t.len()].copy_from_slice(t);
        }
        r
    }

    #[test]
    fn a_run_with_a_budget_that_finishes_with_no_token_is_refused() {
        let e = run_rounds(&mut Fixed(Batch { ring: ring_of(&[]), slots: 0, finished: true }, vec![0; 4], 0), K, 100, VOCAB, &[])
            .unwrap_err().to_string();
        assert!(e.contains("after 0 of 100 tokens the device finished the run"), "{e}");
    }

    /// The device's finished flag must agree with the ring: a batch whose round spent the budget
    /// (or emitted a stop token) and does not finish is refused before another batch is asked for,
    /// and no slot may follow the run's end.
    #[test]
    fn the_finished_flag_must_match_the_runs_end() {
        struct Once(Vec<Batch>);
        impl Rounds for Once {
            fn batch(&mut self, _: u32) -> anyhow::Result<Batch> { Ok(self.0.remove(0)) }
            fn counters(&mut self) -> anyhow::Result<(Vec<u64>, u64)> { Ok((vec![0; 4], 1)) }
        }
        let unfinished = |slots: &[&[i32]]| Batch { ring: ring_of(slots), slots: slots.len(), finished: false };
        // Budget 1, spent by the first round; a second batch would panic (`remove` on an empty list).
        let e = run_rounds(&mut Once(vec![unfinished(&[&[7]])]), K, 1, VOCAB, &[]).unwrap_err().to_string();
        assert!(e.contains("after 1 of 1 tokens the device did not finish the run"), "{e}");
        // A stop token ends the run in the same way.
        let e = run_rounds(&mut Once(vec![unfinished(&[&[3, 7]])]), K, 100, VOCAB, &[7]).unwrap_err().to_string();
        assert!(e.contains("after 2 of 100 tokens the device did not finish the run"), "{e}");
        // A slot after the stop token's round.
        let after = Batch { ring: ring_of(&[&[7], &[8]]), slots: 2, finished: true };
        let e = run_rounds(&mut Once(vec![after]), K, 100, VOCAB, &[7]).unwrap_err().to_string();
        assert!(e.contains("after the run's end"), "{e}");
        // Budget 6 asks for 2 rounds; one slot of 1 token is short of both the end and the batch.
        let e = run_rounds(&mut Once(vec![unfinished(&[&[1]])]), K, 6, VOCAB, &[]).unwrap_err().to_string();
        assert!(e.contains("a batch of 2 rounds filled 1 ring slots before the run's end"), "{e}");
        // More tokens than the budget left.
        let e = run_rounds(&mut Once(vec![unfinished(&[&[1, 2, 3]])]), K, 2, VOCAB, &[]).unwrap_err().to_string();
        assert!(e.contains("emitted 3 tokens with 2 of the budget of 2 left"), "{e}");
    }

    /// The accept kernel counts, for each draft position, the rounds that accepted it. A round's
    /// count is its accepted drafts plus one, except the run's last, which may be cut short.
    #[test]
    fn acceptance_counters_must_match_the_rounds_counts() {
        let five = Batch { ring: ring_of(&[&[1, 2, 3, 4, 5]]), slots: 1, finished: true };
        // Five tokens in one round accepted all four drafts.
        let e = run_rounds(&mut Fixed(five.clone(), vec![0; 4], 1), K, 5, VOCAB, &[]).unwrap_err().to_string();
        assert!(e.contains("so it accepted it"), "{e}");
        assert_eq!(run_rounds(&mut Fixed(five, vec![1; 4], 1), K, 5, VOCAB, &[]).unwrap().accepted, [1; 4]);
        // Two rounds: 2 tokens (one draft), then 3 cut short by stop token 5 (at least two drafts).
        let two = Batch { ring: ring_of(&[&[1, 2], &[3, 4, 5]]), slots: 2, finished: true };
        for (ok, last) in [([2, 1, 0, 0], 2), ([2, 1, 1, 0], 3), ([2, 1, 1, 1], 4)] {
            let out = run_rounds(&mut Fixed(two.clone(), ok.to_vec(), 2), K, 6, VOCAB, &[5]).unwrap();
            assert_eq!((out.accepted, out.accepted_by_round), (ok.to_vec(), vec![1, last]));
        }
        for (bad, want) in [([2, 2, 0, 0], "the ring shows 0 before the last"), ([2, 0, 0, 0], "so it accepted it"),
                            ([2, 1, 0, 1], "the ring shows 0 before the last"), ([3, 1, 0, 0], "the ring shows 1 before the last")] {
            let e = run_rounds(&mut Fixed(two.clone(), bad.to_vec(), 2), K, 6, VOCAB, &[5]).unwrap_err().to_string();
            assert!(e.contains(want), "{bad:?}: {e}");
        }
    }

    /// A device of rounds whose counts are chosen: each accepts `script`'s (accepted, tokens), and leaves the drafts of the next as sure
    /// as `sure` says. It keeps the counts it was asked for.
    struct Choosing {
        dev: Device,
        most: u32,
        sure: Vec<f32>,
        asked: Vec<u32>,
    }

    impl ChosenRounds for Choosing {
        fn first(&mut self) -> anyhow::Result<Vec<f32>> {
            assert!(self.asked.is_empty(), "the first block comes before any round");
            Ok(vec![self.sure.remove(0); self.most as usize])
        }

        fn round(&mut self, drafts: u32) -> anyhow::Result<(Batch, Vec<f32>)> {
            self.asked.push(drafts);
            Ok((self.dev.batch(1)?, vec![self.sure.remove(0); self.most as usize]))
        }

        fn counters(&mut self) -> anyhow::Result<(Vec<u64>, u64)> { self.dev.counters() }
    }

    /// Takes `counts` in order and keeps what it is told.
    struct Listed {
        counts: Vec<u32>,
        picked: Vec<(f32, usize)>,
        saw: Vec<(u32, usize)>,
    }

    impl Chooser for Listed {
        fn pick(&mut self, confidence: &[f32], left: usize) -> u32 {
            self.picked.push((confidence[0], left));
            self.counts[self.picked.len() - 1]
        }

        fn saw(&mut self, drafts: u32, emitted: usize) { self.saw.push((drafts, emitted)); }
    }

    fn listed(counts: &[u32]) -> Listed { Listed { counts: counts.to_vec(), picked: vec![], saw: vec![] } }

    /// The host picks each round's count from the confidences the one before left, and reads every round's tokens.
    #[test]
    fn rounds_take_the_counts_they_are_given() {
        let script = vec![(2, vec![1, 2, 3]), (1, vec![4, 5]), (3, vec![6, 7, 8, 9])];
        let mut dev = Choosing { dev: Device::new(8, &[], script), most: K, sure: vec![0.1, 0.2, 0.3, 0.4], asked: vec![] };
        let mut chooser = listed(&[2, 4, 3]);
        let out = run_chosen_rounds(&mut dev, &mut chooser, K, 8, VOCAB, &[]).unwrap();
        assert_eq!(out.tokens, (1..=8).collect::<Vec<u32>>());
        assert_eq!((dev.asked, &out.verified_by_round), (vec![2, 4, 3], &vec![2, 4, 3]));
        assert_eq!((out.rounds, out.replays, out.accepted_by_round), (3, 3, vec![2, 1, 3]));
        assert_eq!(chooser.picked, [(0.1, 8), (0.2, 5), (0.3, 3)]);
        // The budget cut the last round's fourth token.
        assert_eq!(chooser.saw, [(2, 3), (4, 2), (3, 3)]);
        // A stop token ends the run at its round.
        let mut dev = Choosing { dev: Device::new(100, &[5], vec![(1, vec![4, 5])]), most: K, sure: vec![0.1, 0.2], asked: vec![] };
        let out = run_chosen_rounds(&mut dev, &mut listed(&[2]), K, 100, VOCAB, &[5]).unwrap();
        assert_eq!((out.tokens, out.rounds), (vec![4, 5], 1));
        // No budget, no block.
        let mut dev = Choosing { dev: Device::new(0, &[], vec![]), most: K, sure: vec![], asked: vec![] };
        assert_eq!(run_chosen_rounds(&mut dev, &mut listed(&[]), K, 0, VOCAB, &[]).unwrap().rounds, 0);
    }

    #[test]
    fn a_chosen_round_that_does_not_add_up_is_refused() {
        let run = |script, sure: Vec<f32>, counts: &[u32]| {
            let mut dev = Choosing { dev: Device::new(100, &[], script), most: K, sure, asked: vec![] };
            run_chosen_rounds(&mut dev, &mut listed(counts), K, 100, VOCAB, &[]).unwrap_err().to_string()
        };
        let e = run(vec![(2, vec![1, 2, 3])], vec![0.1, f32::NAN], &[2, 2]);
        assert!(e.contains("round 2 has no usable confidence"), "{e}");
        // More tokens than the round verified rows.
        let e = run(vec![(3, vec![1, 2, 3, 4])], vec![0.1, 0.1], &[2]);
        assert!(e.contains("emitted 4 tokens, outside 1..=3"), "{e}");
        // The budget leaves one token of a last round that verified 2 drafts, so only the counters show how many it accepted.
        let last = |accepted: usize| {
            let script = vec![(accepted, (1..=accepted as i32 + 1).collect())];
            let mut dev = Choosing { dev: Device::new(1, &[], script), most: K, sure: vec![0.1, 0.2], asked: vec![] };
            run_chosen_rounds(&mut dev, &mut listed(&[2]), K, 1, VOCAB, &[])
        };
        assert_eq!(last(2).unwrap().accepted_by_round, [2]);
        let e = last(3).unwrap_err().to_string();
        assert!(e.contains("3 accepted drafts in the last round, which verified 2"), "{e}");
        for count in [0, 5] {
            let e = run(vec![], vec![0.1], &[count]);
            assert!(e.contains(&format!("{count} drafts were chosen for round 1, outside 1..=4")), "{e}");
        }
    }

    /// `--steps 1`: the prefill gives the only token, no round runs, and the report still has one
    /// acceptance entry per draft position.
    #[test]
    fn a_run_with_no_rounds_reports_every_draft_position() {
        let out = run_rounds(&mut Device::new(0, &[], vec![]), K, 0, VOCAB, &[]).unwrap();
        assert_eq!((out.rounds, out.accepted.clone(), out.accepted_by_round.len()), (0, vec![0; 4], 0));
        let r = SpecReport::new(K, true, true, 0.0, None, 40, 812.5, None, 777, &out, 0.0);
        assert_eq!(r.acceptance, [0.0; 4]);
        assert!(r.lines()[2].ends_with("0.000 / 0.000 / 0.000 / 0.000"), "{}", r.lines()[2]);
        assert_eq!(serde_json::to_value(&r).unwrap()["acceptance"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn the_report_carries_throughput_and_acceptance() {
        let script = vec![(3, vec![1, 2, 3, 4]), (3, vec![5, 6, 7, 8]), (4, vec![9, 10, 11, 12, 13])];
        let out = run_rounds(&mut Device::new(10, &[], script), K, 10, VOCAB, &[]).unwrap();
        let r = SpecReport::new(K, true, true, 0.0, None, 40, 812.5, None, 777, &out, 0.25);
        assert_eq!(r.output.len(), 11);
        assert_eq!(r.output[0], 777);
        assert_eq!((r.decode_tok_s, r.rounds), (40.0, 3));
        assert!((r.mean_emitted_per_round - 10.0 / 3.0).abs() < 1e-12);
        assert_eq!(r.acceptance, [1.0, 1.0, 1.0, 1.0 / 3.0]);
        let lines = r.lines().join("\n");
        assert!(lines.contains("40.00 tok/s") && lines.contains("3 rounds") && lines.contains("1.000 / 1.000 / 1.000 / 0.333"), "{lines}");
        let json: serde_json::Value = serde_json::to_value(&r).unwrap();
        for key in ["draft_head", "decode_tok_s", "rounds", "mean_emitted_per_round", "acceptance", "ttft_ms", "output"] {
            assert!(json.get(key).is_some(), "{key} missing from {json}");
        }
        assert_eq!(json["accepted_by_round"], serde_json::json!([3, 3, 4]));
        assert!(json.get("seed").is_none() && json.get("env").is_none() && json.get("mtp_prefill_ms").is_none());
        assert!(lines.contains("812.5 ms to first token (40 prompt tokens, token by token)"), "{lines}");

        // After prompt chunks, the MTP prefill's part of the time to first token.
        let r = SpecReport::new(K, true, true, 0.0, None, 40, 812.5, Some(31.25), 777, &out, 0.25);
        assert!(r.lines()[0].contains("40 prompt tokens in chunks; 31.2 ms of it the MTP prefill"), "{}", r.lines()[0]);
        assert_eq!(serde_json::to_value(&r).unwrap()["mtp_prefill_ms"], 31.25);
    }

    #[test]
    fn a_block_drafters_report_names_it_and_its_block() {
        let out = run_rounds(&mut Device::new(10, &[], vec![(4, vec![1, 2, 3, 4, 5]), (4, vec![6, 7, 8, 9, 10])]), K, 10, VOCAB, &[]).unwrap();
        let report = |chunks| SpecReport::new(K, false, true, 0.0, None, 40, 812.5, None, 777, &out, 0.25).with_block(8, chunks);
        let json = serde_json::to_value(report(true)).unwrap();
        assert_eq!((&json["drafter"], &json["drafts"], &json["block_rows"], &json["prompt_chunks"]), (&"dflash2".into(), &4.into(), &8.into(), &true.into()));
        assert_eq!(json["acceptance"].as_array().unwrap().len(), 4);
        assert!(json.get("index_share").is_none() && json.get("mtp_prefill_ms").is_none(), "{json}");
        let first = report(true).lines()[0].clone();
        assert!(first.contains("--drafter: 4 drafts a round from a block of 8 rows, 4-bit head"), "{first}");
        assert!(first.contains("812.5 ms to first token (40 prompt tokens in chunks)"), "{first}");
        assert!(report(false).lines()[0].contains("(40 prompt tokens, token by token)"), "{}", report(false).lines()[0]);
        assert!(json.get("verified_by_round").is_none(), "{json}");
    }

    /// Spec scenario "A run that chooses its counts": 10 rounds of 2 drafts and 30 of 7, 15 of which accept the seventh.
    #[test]
    fn a_report_of_chosen_counts_lists_them_and_weighs_each_position_by_its_rounds() {
        let counts: Vec<u32> = [vec![2; 10], vec![7; 30]].concat();
        let accepted: Vec<u32> = [vec![1; 10], vec![7; 15], vec![2; 15]].concat();
        let out = Outcome {
            tokens: vec![1; accepted.iter().map(|&a| a as usize + 1).sum()], rounds: 40, replays: 40,
            accepted: (1..=7).map(|i| accepted.iter().filter(|&&a| a >= i).count() as u64).collect(), accepted_by_round: accepted, verified_by_round: counts.clone(),
        };
        let r = SpecReport::new(7, false, true, 0.0, None, 40, 812.5, None, 777, &out, 0.25).with_block(8, true).with_chosen(&out);
        assert_eq!(r.acceptance, [1.0, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5]);
        let lines = r.lines();
        assert_eq!(lines[3], "rounds by drafts verified: 10 of 2, 0 of 4, 0 of 6, 30 of 7");
        assert!(lines[0].contains("up to 7 drafts a round, chosen every round, from a block of 8 rows"), "{}", lines[0]);
        assert_eq!(serde_json::to_value(&r).unwrap()["verified_by_round"], serde_json::json!(counts));
        // No round verified a third draft.
        let few = Outcome { tokens: vec![1; 3], rounds: 1, replays: 1, accepted: vec![1, 1, 0, 0, 0, 0, 0], accepted_by_round: vec![2], verified_by_round: vec![2] };
        assert_eq!(SpecReport::new(7, false, true, 0.0, None, 40, 1.0, None, 7, &few, 0.25).acceptance, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
}

#[test]
fn a_first_token_past_the_vocabulary_is_refused() {
    // The run's one token comes from the prompt; with --steps 1 no round would check it.
    check_first_token(9, 10).unwrap();
    let err = check_first_token(10, 10).unwrap_err().to_string();
    assert!(err.contains("first output token 10 is past the vocabulary of 10"), "{err}");
}
