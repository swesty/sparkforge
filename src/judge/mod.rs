//! The onboarding judge: the one authority that decides whether an agent's patch is kept (spec
//! `model-onboarding`; `tasks.md` section 3). It is this binary, built from a run's base commit, and
//! it never builds or runs a candidate on the host.
//!
//! Built so far: the run repository and patch application ([`repo`], `tasks.md` 3.1), the
//! acceptance rule and speed bar comparison ([`accept`], the rule of `tasks.md` 3.4), and the timing
//! of engines over the step pipe ([`timing`], the measurement of `tasks.md` 3.4).
pub mod accept;
pub mod repo;
pub mod timing;
