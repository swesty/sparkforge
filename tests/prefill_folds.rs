//! The prefill kernels that write MXFP8 themselves (OpenSpec change `fold-prefill-quantizers`), host side:
//! each is its BF16 form with another way of storing the output, and the BF16 forms did not change then.
use sha2::Digest;
use sparkforge::codegen::{self, GDN_PREFILL_KERNEL, GDN_PREFILL_MX8_KERNEL, HC_PREFILL_UP_MX8_KERNEL, QSA_PREFILL_ATTENTION_MX8_KERNEL};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, PlanOpts};
use sparkforge::target::GB10;

fn source() -> String {
    let spec = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 16_384, ctx: 32_768, verify_rows: vec![], mtp: None });
    codegen::generate(&plan).files.into_iter().find(|(name, _)| name == "model.cu").unwrap().1
}

/// Each form that writes BF16 and the one that writes MXFP8.
const FORMS: [(&str, &str); 3] =
    [(GDN_PREFILL_KERNEL, GDN_PREFILL_MX8_KERNEL), ("hc_prefill_up", HC_PREFILL_UP_MX8_KERNEL), ("qsa_prefill_attention", QSA_PREFILL_ATTENTION_MX8_KERNEL)];

#[test]
fn the_bf16_forms_are_the_kernels_from_before_the_mxfp8_ones() {
    let src = source();
    // The digests are of the bodies at `f9eb3e1`, before their templates took an output format, and for `hc_prefill_up` of the
    // body from SHA-1621, which takes streams in tiles too and adds a block output that the down kernel left out of them.
    for ((name, _), digest) in FORMS.into_iter().zip(["20a02575b574d415", "30faaf8d89b43172", "9297501f8094eba7"]) {
        let got: String = sha2::Sha256::digest(codegen::kernel_body(&src, name).unwrap()).iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(got, digest, "{name}");
    }
}

/// The lines of `name`'s body without comments and indentation.
fn lines<'a>(src: &'a str, name: &str) -> Vec<&'a str> {
    codegen::kernel_body(src, name).unwrap().lines().map(|l| l.split("//").next().unwrap().trim()).filter(|l| !l.is_empty()).collect()
}

/// Where an MXFP8 form may differ from its BF16 form: `(first, old, new)` says that `old` lines of the BF16 form, from
/// the one place where `first` stands, are `new` lines of the MXFP8 one.
type Region = (&'static str, usize, usize);

/// The regions of each of [`FORMS`]: the last step, which stores the output. The mixer's also gates the streams there, in
/// another order of rows and clamped to the chunk. The attention's has the output's offset, which its BF16 form takes
/// earlier, and what lets every lane reach the store.
const REGIONS: [&[Region]; 3] = [
    &[("const int t = blk * C + tk, col = ", 2, 10)],
    &[("#pragma unroll\nfor (int q = 0; q < Q; ++q)\n#pragma unroll\nfor (int e = 0; e < 2; ++e) {\nconst int r = ", 2, 2), ("const int r = mt * 16 + (lane >> 2) + e * 8, h = ", 2, 5),
        ("const float2 c = combined(", 1, 1), ("const float f = factors[", 2, 2), ("unsigned packed;", 4, 11)],
    &[("const size_t o = ", 1, 0), ("if (!live) return;", 1, 3), ("*(unsigned*)(out + o", 3, 15)],
];

/// Fails unless `b` is `a` with only `regions` changed, in order: each has its number of lines, and every line before,
/// between and after them is the same.
fn same_outside(a: &[&str], b: &[&str], regions: &[Region]) -> Result<(), String> {
    let (mut i, mut j) = (0, 0);
    let same = |a: &[&str], b: &[&str]| if a == b { Ok(()) } else { Err(format!("{a:#?} became {b:#?}")) };
    for &(first, old, new) in regions {
        let places: Vec<usize> = (0..a.len()).filter(|&p| a[p..].join("\n").starts_with(first)).collect();
        let &[at] = &places[..] else { return Err(format!("{} places hold {first}", places.len())) };
        let n = at.checked_sub(i).ok_or(format!("{first} is out of order"))?;
        same(&a[i..at], b.get(j..j + n).ok_or("the MXFP8 form ends early")?)?;
        (i, j) = (at + old, j + n + new);
    }
    same(&a[i..], b.get(j..).ok_or("the MXFP8 form ends early")?)
}

/// An MXFP8 form is its BF16 form but for the last step, and only the MXFP8 form calls the quantizer.
#[test]
fn an_mxfp8_form_changes_only_the_last_step() {
    let src = source();
    for ((bf16, mx8), regions) in FORMS.into_iter().zip(REGIONS) {
        let (a, b) = (lines(&src, bf16), lines(&src, mx8));
        same_outside(&a, &b, regions).unwrap_or_else(|e| panic!("{mx8}: {e}"));
        let quantizes = |l: &[&str]| l.iter().any(|l| l.contains("mx8_quant8"));
        assert!(!quantizes(&a) && quantizes(&b), "{mx8} does not quantize where {bf16} stores");
    }
}

/// The comparison refuses a line added anywhere to an MXFP8 form, and a changed one everywhere but in the last step.
#[test]
fn an_instruction_outside_the_last_step_is_refused() {
    const EXTRA: &str = "if (tokens == 7) return;";
    let src = source();
    for ((bf16, mx8), regions) in FORMS.into_iter().zip(REGIONS) {
        let (a, b) = (lines(&src, bf16), lines(&src, mx8));
        for at in 0..=b.len() {
            let mut c = b.clone();
            c.insert(at, EXTRA);
            assert!(same_outside(&a, &c, regions).is_err(), "{mx8}: a line added at {at} passes");
        }
        let passes = (0..b.len()).filter(|&at| { let mut c = b.clone(); c[at] = EXTRA; same_outside(&a, &c, regions).is_ok() }).count();
        assert_eq!(passes, regions.iter().map(|r| r.2).sum::<usize>(), "{mx8}: lines that may change");
    }
}
