//! The per-token decode estimate `verify --bench` prints, from isolated kernel timings (host only,
//! so `cargo test` covers the arithmetic without a GPU).
use crate::plan::Plan;
use std::collections::HashMap;

/// One `verify` result row.
#[derive(Clone, Debug)]
pub struct Row {
    pub kernel: String,
    pub case: String,
    pub err: f64,
    pub us: Option<f64>,
    pub gbs: Option<f64>,
}

/// The kernel entries `verify` launched in the open shared-row case, recorded where each launch
/// returns. A shared row is pushed only through its [`Case`] ([`Case::push`]), which takes these
/// as its evidence, so a kernel a check found but never dispatched is not covered. Interior
/// mutability lets the launch closures a check builds record through a shared reference.
#[derive(Default)]
pub struct Launches {
    launched: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Failing rows from cases that ended without their row, for [`Rows::finish`].
    abandoned: std::cell::RefCell<Vec<Row>>,
    /// Whether a [`Case`] is open: cases do not nest, since each empties the record.
    open: std::cell::Cell<bool>,
}

impl Launches {
    /// Records `entry` as launched when `launch` succeeded, and returns `launch` unchanged. An
    /// entry already recorded allocates nothing, so a timed loop pays only the lookup.
    pub fn record<T, E>(&self, entry: &str, launch: Result<T, E>) -> Result<T, E> {
        if launch.is_ok() {
            let mut set = self.launched.borrow_mut();
            if !set.contains(entry) {
                set.insert(entry.to_owned());
            }
        }
        launch
    }

    /// The entries recorded since the last call, leaving the record empty.
    fn take(&self) -> std::collections::BTreeSet<String> {
        std::mem::take(&mut *self.launched.borrow_mut())
    }

    /// Opens one shared-row case: the row labelled `kernel` that covers the kernels in `names`, for
    /// `case` (for example `seq 1000`). Empties the record, so launches from before the case never
    /// count for it. The case ends when [`Case::push`] pushes its row; if it drops first (a return,
    /// a `continue`, an error), each kernel in `names` gets a failing row in [`Rows::finish`], so an
    /// earlier case's row cannot hide it. Bind it to a named variable (`let case = ...`).
    ///
    /// # Panics
    /// If another case is still open.
    #[must_use = "a case that drops without pushing its row fails its kernels"]
    pub fn case(&self, names: &[&str], kernel: &str, case: &str) -> Case<'_> {
        assert!(!self.open.replace(true), "a shared-row case is already open; cases do not nest");
        self.take();
        Case { log: self, names: names.iter().map(|n| n.to_string()).collect(), kernel: kernel.into(), case: case.into(), pushed: false }
    }
}

/// One open shared-row case ([`Launches::case`]). [`Case::push`] ends it with its row; dropping it
/// without one leaves a failing row for each of its kernels. The next case empties the launch
/// record when it opens, so no launch outlives its case.
pub struct Case<'a> {
    log: &'a Launches,
    names: Vec<String>,
    kernel: String,
    case: String,
    pushed: bool,
}

impl Case<'_> {
    /// Ends the case with its row: labelled with the case's kernel, for `case`, pushed into `rows`
    /// only if every kernel the case names has a launch recorded since the case opened. Otherwise
    /// the row is dropped, every kernel the case names gets a failing row (so an earlier row
    /// covering it does not hide this case), and this returns false: a case either pushes its row
    /// or fails all its kernels. The row's own label covers nothing, even if it matches a kernel's
    /// name.
    pub fn push(mut self, rows: &mut Rows, case: String, err: f64, us: Option<f64>, gbs: Option<f64>) -> bool {
        self.pushed = true;
        let launched = self.log.take();
        let names: Vec<&str> = self.names.iter().map(String::as_str).collect();
        rows.push_shared(&names, &launched, Row { kernel: self.kernel.clone(), case, err, us, gbs })
    }
}

impl Drop for Case<'_> {
    fn drop(&mut self) {
        self.log.open.set(false);
        if !self.pushed {
            let case = format!("the {} case ({}) ended without its row", self.kernel, self.case);
            let failing = self.names.iter().map(|n| Row { kernel: n.clone(), case: case.clone(), err: f64::INFINITY, us: None, gbs: None });
            self.log.abandoned.borrow_mut().extend(failing);
        }
    }
}

/// `verify`'s result rows and the kernel entries they cover. A row covers the kernel it is named
/// for, and a shared row ([`Case::push`]) covers the kernels its case names only when the case
/// launched every one (otherwise each of them gets a failing row), so no entry counts as checked
/// without a row. [`Rows::finish`] appends a
/// failing row for each kernel of an abandoned case and for each generated kernel no row covered.
#[derive(Default)]
pub struct Rows {
    rows: Vec<Row>,
    checked: std::collections::BTreeSet<String>,
}

impl Rows {
    /// Appends a row for one kernel, which covers the kernel it is named for.
    pub fn push(&mut self, row: Row) {
        self.checked.insert(row.kernel.clone());
        self.rows.push(row);
    }

    /// Appends `row` and covers the kernels in `names` if each is in `launched`; otherwise pushes a
    /// failing row for every kernel in `names`, and returns false. A kernel without a recorded
    /// launch says so; one with a launch names the kernels that had none. Private: the only
    /// evidence a shared row takes is its case's recorded launches ([`Case::push`]).
    fn push_shared(&mut self, names: &[&str], launched: &std::collections::BTreeSet<String>, row: Row) -> bool {
        let missing: Vec<&str> = names.iter().copied().filter(|n| !launched.contains(*n)).collect();
        if !missing.is_empty() {
            for &name in names {
                let case = if missing.contains(&name) {
                    format!("no recorded launch for the {} row ({})", row.kernel, row.case)
                } else {
                    format!("the {} row ({}) was not pushed: no recorded launch of {}", row.kernel, row.case, missing.join(", "))
                };
                self.push(Row { kernel: name.into(), case, err: f64::INFINITY, us: None, gbs: None });
            }
            return false;
        }
        self.checked.extend(names.iter().map(|e| e.to_string()));
        self.rows.push(row);
        true
    }

    /// Every row, then a failing row for each kernel of a case `launches` saw end without its row,
    /// then one for each kernel `g` generated that no row covered
    /// ([`crate::codegen::unchecked_rows`]); `loaded` says whether the engine has its function.
    ///
    /// # Panics
    /// If a case is still open: its failing rows would be queued only after this returns.
    pub fn finish(mut self, launches: &Launches, g: &crate::codegen::Generated, loaded: impl Fn(&str) -> bool) -> Vec<Row> {
        assert!(!launches.open.get(), "verify finished with a shared-row case still open");
        for row in launches.abandoned.take() {
            self.push(row);
        }
        let unchecked = crate::codegen::unchecked_rows(g, &self.checked, loaded);
        self.rows.extend(unchecked);
        self.rows
    }
}

/// Sum of isolated kernel times for one decode token (no launch gaps, no graph). None if a kernel
/// the token needs was not generated or not timed. With a timed `moe layer` row (the whole MoE layer
/// after attention, router included, as `verify` measures it), that row stands for the layer's MoE.
/// Otherwise an expert GEMV counts once per active expert, except a grouped one (NVFP4, one launch
/// for every active expert), which counts once per layer. A shared expert adds its two GEMVs and
/// one SiLU-and-multiply, and has no estimate when its width differs from the routed one (the only
/// width `silu_mul` is generated at).
pub fn token_estimate_us(p: &Plan, rows: &[Row]) -> Option<f64> {
    let t: HashMap<&str, f64> = rows.iter().filter_map(|r| Some((r.kernel.as_str(), r.us?))).collect();
    let g = |k: &str| t.get(k).copied();
    // Launches per layer of a routed-expert GEMV: one when grouped, else one per active expert.
    let launches = |linear: &str, active: u32| {
        let grouped = p.gemv.iter().any(|g| g.linear == linear && g.fp4.as_ref().is_some_and(|f| f.experts > 0));
        if grouped { 1.0 } else { active as f64 }
    };
    let mut layer = 2.0 * g("rmsnorm")? + g("gemv_qkv_proj")? + g("rope_kv_append")? + g("attn_decode (split+combine)")? + g("gemv_o_proj")?;
    match &p.model.moe {
        None => layer += g("gemv_gate_up_proj")? + g("silu_mul")? + g("gemv_down_proj")?,
        Some(_) if g("moe layer").is_some() => layer += g("moe layer")?,
        Some(e) => {
            let k = e.experts_per_tok;
            layer += g("gemv_router")? + launches("expert_gate_up", k) * g("gemv_expert_gate_up")? + k as f64 * g("silu_mul")?
                + launches("expert_down", k) * g("gemv_expert_down")?;
            if e.shared_experts > 0 {
                // The shared expert has its own SiLU-and-multiply between its GEMVs. `silu_mul` is
                // generated at the routed width only, so a shared expert of another width has no
                // activation kernel yet, and the token cannot be estimated.
                if e.shared_intermediate != e.expert_intermediate {
                    return None;
                }
                layer += g("gemv_shared_gate_up")? + g("silu_mul")? + g("gemv_shared_down")?;
            }
        }
    }
    Some(p.model.layers as f64 * layer + g("rmsnorm")? + g("gemv_lm_head")?)
}

/// Prefill time for the planned prompt length from isolated kernel times: per layer the q/k/v,
/// o_proj and MLP GEMMs (for MoE, the router, one expert GEMM pair per expert the prompt can reach
/// at the planned tokens per expert, and the shared expert's pair) and `attn_prefill` over the whole prompt from position
/// 0, then `gemv_lm_head` once for the last position. Norms, RoPE and activations are not included.
/// Returns (microseconds, prompt tokens), or the name of the kernel that has no timing.
pub fn prefill_estimate_us(p: &Plan, rows: &[Row]) -> Result<(f64, u32), String> {
    let t: HashMap<&str, f64> = rows.iter().filter_map(|r| Some((r.kernel.as_str(), r.us?))).collect();
    let g = |k: &str| t.get(k).copied().ok_or_else(|| format!("{k} was not generated or not timed"));
    let tokens = p.gemm.iter().find(|t| t.linear == "qkv_proj").ok_or("no qkv_proj GEMM is planned")?.m;
    // attn_prefill is timed at several prompt lengths; the estimate takes the planned one.
    let attn_case = format!("{tokens} rows from position 0,");
    let attn = rows.iter().find(|r| r.kernel == "attn_prefill" && r.case.starts_with(&attn_case)).and_then(|r| r.us)
        .ok_or_else(|| format!("attn_prefill at {tokens} rows was not generated or not timed"))?;
    let mut layer = g("gemm_qkv_proj")? + attn + g("gemm_o_proj")?;
    match &p.model.moe {
        None => layer += g("gemm_gate_up_proj")? + g("gemm_down_proj")?,
        Some(e) => {
            // A prompt of T tokens routes each to `experts_per_tok` experts, so it reaches at most
            // T x experts_per_tok of them.
            let reached = (tokens as u64 * e.experts_per_tok as u64).min(e.num_experts as u64);
            layer += g("gemm_router")? + reached as f64 * (g("gemm_expert_gate_up")? + g("gemm_expert_down")?);
            if e.shared_experts > 0 {
                layer += g("gemm_shared_gate_up")? + g("gemm_shared_down")?;
            }
        }
    }
    Ok((p.model.layers as f64 * layer + g("gemv_lm_head")?, tokens))
}
