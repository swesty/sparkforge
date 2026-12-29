use sparkforge::{config::ModelSpec, fp4::{e4m3, e4m3_encode, Operands, Rng}, plan, target::GB10};

#[test]
fn e4m3_encode_round_trips_every_code_rounds_ties_to_even_and_saturates() {
    for code in (0u8..=255).filter(|c| c & 0x7f != 0x7f) {
        assert_eq!(e4m3_encode(e4m3(code) as f32), code, "code {code:#04x}");
    }
    // Between 1 (0x38) and 1.125 (0x39), the midpoint goes to the even code; just above, up.
    assert_eq!((e4m3_encode(1.0625), e4m3_encode(1.0626)), (0x38, 0x39));
    // Between 1.125 (0x39) and 1.25 (0x3a), the midpoint goes up to the even code.
    assert_eq!(e4m3_encode(1.1875), 0x3a);
    // Subnormal step 2^-9: half of it ties to zero (even), more rounds up.
    assert_eq!((e4m3_encode(2f32.powi(-10)), e4m3_encode(1.01 * 2f32.powi(-10))), (0x00, 0x01));
    assert_eq!((e4m3_encode(1e6), e4m3_encode(-1e6), e4m3_encode(-0.0)), (0x7e, 0xfe, 0x80));
}

#[test]
fn one_expert_operands_hold_one_copy_whatever_the_source_count() {
    // verify's F9 tail fixtures edit and pack one routed expert: its host copy must not grow with
    // the number of experts in the operands it comes from.
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    for linear in ["expert_gate_up", "expert_down"] {
        let g = p.gemv.iter().find(|g| g.linear == linear).and_then(|g| g.fp4.clone()).unwrap();
        let (n, k, gst) = (128, 64, g.gscale_stride as usize);
        let (cb, sb) = (n * k / 2, n * k / 16);
        let x: Vec<f64> = (0..k).map(|i| i as f64 / 7.0 - 3.0).collect();
        for experts in [1, 3, 10] {
            let o = Operands::random(&g, n, k, experts, &mut Rng(9));
            for e in [0, experts - 1] {
                let one = o.expert(&g, e);
                assert_eq!((one.experts, one.codes.len(), one.scales.len(), one.gscale.len()), (1, cb, sb, gst), "{linear}: {experts} experts");
                let ((w, sf), (w1, sf1)) = (o.packed().unwrap(), one.packed().unwrap());
                assert_eq!((&w1[..], &sf1[..]), (&w[e * cb..(e + 1) * cb], &sf[e * sb..(e + 1) * sb]), "{linear}: copy {e} packs as in the bank");
                assert_eq!(one.reference(&g, &[0], &x).unwrap(), o.reference(&g, &[e as u32], &x).unwrap(), "{linear}: copy {e}");
            }
        }
    }
}
