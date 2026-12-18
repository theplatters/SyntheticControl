# SyntheticControl.jl roadmap

This file contains outstanding work only. Classic SCM, pairwise penalized SCM,
Tables.jl input/output, fit diagnostics, specification sensitivity, placebo
inference, the unified robustness suite, and the Makie plotting suite are
implemented and therefore are not listed as TODOs.

## Priority 0 — next milestone: staggered adoption

### Define an estimator interface before adding more methods

**Priority:** P0; prerequisite for staggered adoption and every later
estimator.

**Implementation plan:**

1. Define the smallest internal protocol needed by shared infrastructure:
   fitted data, donor weights, observed/counterfactual paths, treatment
   metadata, diagnostics, and reconstruction of an equivalent refit problem.
2. Replace hard-coded unions of classic and penalized result types in
   diagnostics, robustness, Tables.jl reporting, and specification refits with
   dispatch on that protocol. Do not introduce an abstract supertype unless it
   improves dispatch over trait-style functions.
3. Keep estimator-specific objectives and caches in separate source files;
   shared code should consume public accessors rather than concrete fields.
4. Add contract tests that run classic and pairwise penalized SCM through
   diagnostics, tables, robustness, and plotting before introducing a third
   estimator.
5. Document which protocol capabilities are required for baseline reporting,
   robustness refits, inference, and plotting so future methods can opt into
   supported layers incrementally.

**Possible references:**

- [`src/SyntheticControl.jl`](src/SyntheticControl.jl)
- [`src/diagnostics.jl`](src/diagnostics.jl)
- [`src/robustness.jl`](src/robustness.jl)
- [`src/suite.jl`](src/suite.jl)
- [`docs/src/robustness_suite.md`](docs/src/robustness_suite.md)

### Implement partially pooled SCM for staggered adoption

**Priority:** P0; this is the next estimator to implement.

**Implementation plan:**

1. Add a staggered panel type that stores one adoption time per unit
   (`nothing` for never treated), validates absorbing treatment and no
   pre-adoption exposure, and preserves native unit/time identifier types.
2. Define the estimands and evaluation horizon explicitly: treated-unit and
   cohort effects, event-time ATT, and an overall ATT. Build fixed donor pools
   that remain untreated through the requested event-time horizon; this may
   include clean not-yet-treated units as well as never-treated units.
3. Add `StaggeredSyntheticControlProblem` and
   `StaggeredSyntheticControlResult`. Store the treatment schedule, donor mask
   for each treated unit/cohort, unit-specific weights, intercept shifts,
   individual and pooled imbalance, event-time support counts, and effect
   paths.
4. Implement the partially pooled objective from Ben-Michael, Feller, and
   Rothstein. A pooling parameter should trade off normalized unit-specific
   imbalance against normalized aggregate imbalance; expose separate and
   fully pooled endpoints for validation.
5. Start with outcome-history balance and simplex donor weights. Add auxiliary
   covariates and unit intercept shifts in the same problem API once the core
   objective is verified.
6. Implement `solve`, typed diagnostics, and stable Tables.jl reports for
   treatment schedules, donor weights, unit/cohort paths, event-time effects,
   aggregate effects, and balance measures.
7. Add deterministic generated-panel tests covering simultaneous adoption,
   genuinely staggered adoption, never-treated and not-yet-treated donors,
   donor contamination at the event horizon, heterogeneous pre-periods,
   pooling-parameter endpoints, and insufficient support.
8. Validate numerical results against `augsynth::multisynth` fixtures and the
   paper's simulation design before optimizing allocations or adding
   parallelism.

**Possible references:**

- Ben-Michael, Feller, and Rothstein,
  [_Synthetic Controls with Staggered Adoption_](https://www.nber.org/papers/w28886)
- [Published JRSS-B article](https://doi.org/10.1111/rssb.12448)
- [`augsynth::multisynth`](https://github.com/ebenmichael/augsynth)
- [`docs/src/tables.md`](docs/src/tables.md)

### Extend reporting, plotting, and robustness to staggered results

**Priority:** P0 for tables and the event-study plot; P1 for the complete
robustness and inference integration.

**Implementation plan:**

1. Make stored Tables.jl reports the canonical boundary before adding Makie
   recipes. Include event time, calendar time, cohort/adoption time, treated
   unit, support count, actual, synthetic, effect, and aggregation weight.
2. Add backend-independent Makie recipes for event-time ATT, cohort effects,
   and treated-versus-synthetic paths. Show changing event-time support and do
   not silently connect unsupported horizons.
3. Add staggered-specific diagnostics for individual versus pooled imbalance,
   donor reuse/concentration, support attrition, and sensitivity to the
   pooling parameter.
4. Implement leave-one-treated-unit/cohort-out and leave-one-donor-out checks.
   Define adoption-time/placebo reassignment rules explicitly so pseudo-treated
   units never contaminate their own donor pools.
5. Add delete-one treated-unit jackknife uncertainty after the point estimator
   matches reference results. Keep uncertainty output typed and separate from
   rendering.
6. Integrate the new analyses with suite-level states only after their result
   and failure semantics are stable; reporting and plotting must consume
   stored results and never refit.

**Possible references:**

- [`docs/src/visualization.md`](docs/src/visualization.md)
- [`docs/src/robustness.md`](docs/src/robustness.md)
- [`docs/src/robustness_suite.md`](docs/src/robustness_suite.md)
- [Staggered-adoption article and donor-pool discussion](https://academic.oup.com/jrsssb/article/84/2/351/7056152)

## Priority 1 — method foundations

### Support explicit missing-data and unbalanced-panel policies

**Priority:** P1; keep strict rejection as the default and complete this after
the staggered estimator's balanced-panel MVP.

**Implementation plan:** Add explicit policies for complete-case window
selection, user-supplied imputation, and estimator-supported missingness.
Represent observation masks separately from numeric matrices, validate common
comparison windows, and test that no policy leaks post-treatment outcomes into
fitting. Never drop rows or donors silently.

**Possible references:** [`docs/src/tables.md`](docs/src/tables.md) and the
staggered-adoption paper's discussion of calendar-time versus event-time
balance.

### Implement elastic-net SCM with intercepts and relaxed weights

**Priority:** P1; distinct from the implemented pairwise-distance penalized
SCM.

**Implementation plan:** Add a separate problem/result type supporting an
intercept, optional sum-to-one restriction, negative weights, and ridge/lasso
mixing. Use a convex solver with explicit convergence metadata, then integrate
the estimator protocol, cross-validation, diagnostics, robustness refits, and
Tables.jl reports.

**Possible references:** Doudchenko and Imbens,
[_Balancing, Regression, Difference-in-Differences and Synthetic Control
Methods: A Synthesis_](https://www.nber.org/papers/w22791).

### Add tuning and validation APIs

**Priority:** P1; required before regularized estimators are production-ready.

**Implementation plan:** Define rolling or blocked pre-treatment validation
splits, estimator-specific parameter grids, deterministic selection rules, and
typed tuning results. Report validation loss separately from training MSPE and
allow the selected specification to be reconstructed without rerunning the
search.

**Possible references:** the validation design in the staggered-adoption paper,
the package's [`src/specification.jl`](src/specification.jl), and
[`src/diagnostics.jl`](src/diagnostics.jl).

### Complete method-oriented documentation

**Priority:** P1; update alongside the staggered estimator.

**Implementation plan:** Add the diagnostics, robustness, specification, and
suite pages to the documentation landing-page navigation. Add a capability
matrix showing which estimators support Tables input, diagnostics, robustness,
inference, specification sensitivity, and plotting. Include one end-to-end
staggered-adoption example with tested output.

**Possible references:** [`docs/src/index.md`](docs/src/index.md) and
[`docs/make.jl`](docs/make.jl).

## Priority 2 — additional estimators

### Synthetic difference-in-differences

**Priority:** P2; implement after the shared estimator protocol and staggered
SCM.

**Implementation plan:** Add unit and time weight problems, intercept and
regularization parameters, ATT estimation, placebo/jackknife variance, and
typed balance diagnostics. Reuse staggered treatment metadata where the
identification and donor rules agree, but keep the SDID objective separate.

**Possible reference:** Arkhangelsky et al.,
[_Synthetic Difference-in-Differences_](https://www.aeaweb.org/articles?id=10.1257/aer.20190159).

### Generalized SCM and matrix completion

**Priority:** P2.

**Implementation plan:** First introduce a common counterfactual-path result
interface. Then implement interactive fixed effects with factor-number
selection and nuclear-norm matrix completion as separate estimators. Add
simulation tests for low-rank panels, treatment-time masking, rank selection,
and extrapolation failure.

**Possible references:** Xu, _Generalized Synthetic Control Method_; Athey et
al., [_Matrix Completion Methods for Causal Panel Data
Models_](https://www.nber.org/papers/w25132).

### Augmented, proximal, and de-biased SCM

**Priority:** P2.

**Implementation plan:** Implement augmented SCM first because its outcome
model and bias correction can reuse the staggered panel/result interfaces.
Treat proximal and de-biased estimators as separate follow-ups with explicit
assumptions and estimator-specific uncertainty objects; do not present
placebo p-values as substitutes for their asymptotic intervals.

**Possible references:** Ben-Michael, Feller, and Rothstein,
[_The Augmented Synthetic Control Method_](https://www.nber.org/papers/w28885),
and [`augsynth`](https://github.com/ebenmichael/augsynth).

## Priority 3 — scale and interoperability

### Extend diagnostics and hidden-bias sensitivity

**Priority:** P3.

**Implementation plan:** Add out-of-sample forecast metrics, explicit donor
sparsity/concentration warnings, and hidden-bias or effect-bound sensitivity
objects. Keep these distinct from the implemented specification-sensitivity
refits and document the assumptions behind every bound.

**Possible references:** [`docs/src/diagnostics.md`](docs/src/diagnostics.md)
and [`docs/src/specification_sensitivity.md`](docs/src/specification_sensitivity.md).

### Cross-language schemas

**Priority:** P3.

**Implementation plan:** Stabilize Tables.jl schemas first, then expose thin R
and Python wrappers that construct problems, call `solve`, and return plain
tables/arrays. Avoid leaking Julia cache or Makie types across the boundary.

**Possible references:** [`ext/SyntheticControlTablesExt.jl`](ext/SyntheticControlTablesExt.jl),
PythonCall.jl, and RCall.jl.

### GPU and large-panel execution

**Priority:** P3; only after profiling identifies solver or refit bottlenecks.

**Implementation plan:** Benchmark threaded robustness and staggered refits,
separate batched linear algebra from small optimization problems, and add GPU
kernels only for measured high-volume operations. Require CPU/GPU numerical
agreement tests and retain a dependency-light CPU path.

**Possible references:** [`src/robustness.jl`](src/robustness.jl),
[`src/suite.jl`](src/suite.jl), and CUDA.jl.
