use sparkforge::{config::ModelSpec, fp4::{Operands, Rng}, plan, target::GB10};

#[test]
fn one_expert_operands_hold_one_copy_whatever_the_source_count() {
    // verify's F9 tail fixtures edit and pack one routed expert: its host copy must not grow with
    // the number of experts in the operands it comes from.
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768 });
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
