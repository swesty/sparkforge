//! The prefill kernels that write MXFP8 themselves (OpenSpec change `fold-prefill-quantizers`), host side:
//! each is its BF16 form with another way of storing the output, and the BF16 forms did not change.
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
    // The digests are of the bodies at `f9eb3e1`, before their templates took an output format.
    for ((name, _), digest) in FORMS.into_iter().zip(["20a02575b574d415", "c30c2411a1c9f213", "9297501f8094eba7"]) {
        let got: String = sha2::Sha256::digest(codegen::kernel_body(&src, name).unwrap()).iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(got, digest, "{name}");
    }
}

/// The lines of `name`'s body without comments and indentation.
fn lines<'a>(src: &'a str, name: &str) -> Vec<&'a str> {
    codegen::kernel_body(src, name).unwrap().lines().map(|l| l.split("//").next().unwrap().trim()).filter(|l| !l.is_empty()).collect()
}

/// The lines of `a` that are not in its longest common subsequence with `b`.
fn replaced<'a>(a: &[&'a str], b: &[&str]) -> Vec<&'a str> {
    let mut common = vec![vec![0; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            common[i][j] = if a[i] == b[j] { 1 + common[i + 1][j + 1] } else { common[i + 1][j].max(common[i][j + 1]) };
        }
    }
    let (mut j, mut out) = (0, vec![]);
    for (i, line) in a.iter().enumerate() {
        if common[i][j] == common[i + 1][j] {
            out.push(*line);
        } else {
            j += (j..b.len()).position(|j| b[j] == *line).unwrap() + 1;
        }
    }
    out
}

/// An MXFP8 form keeps every line of its BF16 form but the few of its last step, which stores the output (the mixer's
/// also gates the streams there, in another order of rows), and only the MXFP8 form calls the quantizer.
#[test]
fn an_mxfp8_form_replaces_only_the_lines_of_the_last_step() {
    let src = source();
    for ((bf16, mx8), most) in FORMS.into_iter().zip([2, 11, 3]) {
        let (a, b) = (lines(&src, bf16), lines(&src, mx8));
        let (stored, quantized) = (replaced(&a, &b), replaced(&b, &a));
        assert_eq!(stored.len(), most, "{mx8} replaces {stored:#?}");
        assert!(!a.iter().any(|l| l.contains("mx8_quant8")) && quantized.iter().any(|l| l.contains("mx8_quant8")), "{mx8} does not quantize where {bf16} stores");
    }
}
