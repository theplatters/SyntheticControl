# Staggered Adoption Architecture and Implementation Plan

This is the architecture audit and phase record for partially pooled
synthetic control with staggered adoption. Each phase is independently
reviewable.

## Current architecture and coupling points

Before the protocol migration, shared code recognized only classic and
penalized fits through hard-coded unions.

| Layer | Concrete fields read | Purpose |
| --- | --- | --- |
| Diagnostics | `data.Y1`, `data.Y0`, `W`, `V`, `mspe`, `objective` | residuals, donor/predictor summaries, objective reporting |
| Robustness | problem/result `data`, `W`, `V`, configuration fields | identity checks, refits, original weights and objectives |
| Suite | problem association, diagnostics, component result fields | orchestration and stored states |
| Tables | `data` identifiers/matrices and `W` | weights, balance, paths, diagnostics |
| Makie | `data`, `W`, robustness paths/statistics | prepared paths and rendering |

Estimator calculations remain in estimator files. Tables and Makie consume
accessors or stored values and never fit, normalize, or aggregate an
estimator-specific quantity.

## Proposed estimator protocol

The implemented universal result protocol uses ordinary dispatch:

- `estimator_data(x)`: identity-bearing aligned data;
- `donor_weights(fit)`: stored donor weights, vector or matrix;
- `predictor_weights(fit)`: weights or `nothing`;
- `estimator_name(fit)`: stable reporting symbol;
- `objective_value(fit)`: stored objective;
- `solver_metadata(fit)`: stable named tuple, using `missing` when absent.

Internal capabilities are `supports_predictor_diagnostics`,
`supports_single_treated_path`, `supports_refitting`, and
`supports_specification_sensitivity`; `_rebuild_problem` is the refit hook.
Ordinary dispatch is preferable because these capabilities correspond to
concrete operations and can be implemented independently. An abstract
supertype would not remove any protocol method or represent partial support.

## Capability matrix

| Type | Accessors | Predictor diagnostics | Single path | Robustness/specification refits | Staggered effects |
| --- | --- | --- | --- | --- | --- |
| Classic result/problem | yes | yes | yes | yes | no |
| Penalized result/problem | yes | yes | yes | yes | no |
| Staggered result/problem | yes | no | no | deferred | yes |

Data identity, weights, name, objective, and metadata are universal.
Predictor diagnostics, single-treated paths, refits, and staggered aggregation
are optional.

## Staggered problem and result design

`StaggeredSyntheticControlPanelData` stores a balanced finite `T × N` outcome
matrix, native unit/time values, adoption times (`nothing` means never), and
cached indices. It rejects duplicate or unordered times/units, unobserved
adoption times, first-period adoption, and panels without treated units.
Tables input also validates one row per unit/time and an absorbing Boolean or
zero/one treatment column.

`StaggeredSyntheticControlProblem` stores required horizon and pooling ν,
optional recent pre-period count, ridge strength, solver controls, fixed donor
masks, and unit-specific pre-period indices. The result stores the full weight
matrix, donor masks, event-time effects and support, overall ATT, unit paths,
tuning values, and `StaggeredFitDiagnostics`.

Stable schemas are:

- weights: `treated_unit, adoption_time, donor, donor_adoption_time, weight`;
- paths: `treated_unit, adoption_time, time, event_time, actual, synthetic, gap`;
- effects: `event_time, att, support_count`.

## Mathematical definitions

Adoption is event time zero. For horizon (K),

```math
\widehat\tau_{jk}=Y_{A_j+k,j}-\sum_i\gamma_{ij}Y_{A_j+k,i}.
```

`ATT(k)` equally averages units observed at event time `k`. Overall ATT
equally averages supported event-time ATTs, avoiding implicit overweighting
of early cohorts. With lagged residuals (r_{j\ell}),

```math
q_{sep}^2=J^{-1}\sum_jL_j^{-1}\sum_\ell r_{j\ell}^2,
\quad
q_{pool}^2=L^{-1}\sum_\ell\left(J^{-1}\sum_{j:L_j\geq\ell}r_{j\ell}\right)^2.
```

After fitting the separate reference `Γsep`, minimize

```math
(1-\nu)q_{sep}^2/q_{sep}^2(\Gamma^{sep})+
\nu q_{pool}^2/q_{pool}^2(\Gamma^{sep})+
\lambda\|\Gamma\|_F^2.
```

Each column lies on its eligible-donor simplex. Zero active normalization
scales impose zero loss (`0/0=0`, positive/zero=`Inf`). ν is explicit; it has
no hidden default. Endpoints ν=0 and ν=1 are valid.

## Donor-pool rules

With never treatment represented by infinity,

```math
\mathcal D_j(K)=\{i:i\ne j,\ A_i>A_j+K\}.
```

The pool is fixed over fitting and evaluation. Never-treated units are clean.
Not-yet-treated units are eligible only when adoption is strictly after the
last requested event period; treatment on that endpoint is ineligible. Every
treated unit needs at least one donor.

## Implementation phases

### Phase 1 — estimator protocol

- Files: `src/estimator_protocol.jl`, diagnostics, robustness,
  specification, visualization, both extensions, protocol tests.
- Public API: the six accessors above.
- Internal API: capability functions, `_validate_problem_fit`,
  `_rebuild_problem`.
- Tests: classic and penalized contracts through diagnostics, robustness,
  Tables, and plotting.
- Completion: no extension result unions or concrete shared fit-field reads;
  prior behavior passes unchanged.

### Phase 2 — staggered point estimator

- Files: `src/staggered_scm.jl`, module exports/includes.
- Public API: panel/problem/result/diagnostic types, `solve`, ATT accessors.
- Internal API: donor masks, exact simplex projection, loss/gradient and
  projected-gradient line search.
- Tests: validation, strict eligibility, simplex constraints, changing
  support, ν endpoints, zero normalization, deterministic/generic inputs.
- Completion: ineligible weights are zero, columns sum to one, and stored ATT
  follows documented support.

### Phase 3 — Tables reporting

- Files: Tables extension and `docs/src/tables.md`.
- Public API: staggered `from_table`, `staggered_weights`, `staggered_paths`;
  `event_time_att` is a column table.
- Internal API: single-pass staggered table materialization.
- Tests: column/row/schema-less sources, shuffled rows, absorption, duplicate
  and balance failures, generic identifiers, exact schemas.
- Completion: reports read stored fields only and classic input remains
  compatible.

### Phase 4 — visualization

- Files: core visualization hooks, Makie extension, visualization docs.
- Public API: event-study, cohort-gap, and staggered-path recipes plus
  mutating forms.
- Internal API: three recipes consuming stored results.
- Tests: construction, children, attributes, Axis preservation, shrinking
  support.
- Completion: plotting contains no fitting or ATT calculation.

### Phase 5 — reference validation and release hardening

- Files: `test/fixtures/staggered/`, staggered tests/docs.
- Public API: none expected.
- Internal API: fixture loader only if required; no runtime dependency.
- Tests: checked-in `augsynth::multisynth` outputs for ν endpoints/interior,
  simultaneous/staggered adoption, unequal histories, and paper simulation;
  Float32 tolerance and allocation baseline.
- Completion: fixture provenance/version/tolerances documented, full tests and
  docs pass.

### Phase 6 — intercept extension

- Files: staggered estimator, tests/docs, reporting only if intercepts are
  exposed.
- Public API: explicit intercept option; no silent default change.
- Internal API: intercept-aware residuals and counterfactuals.
- Tests: translation invariance, endpoint/reference parity, stored-path
  consistency, no post-treatment leakage.
- Completion: documented reference agreement and estimand interpretation.

## Tests and reference fixtures

Generated panels cover simultaneous and staggered adoption, never and
not-yet-treated donors, endpoint contamination, unequal histories, shrinking
support, perfect fit, and insufficient support. External fixtures must be
plain checked-in data with R/`augsynth` version, call, seed, input, and output;
tests must not install R or add a Julia dependency.

## Explicitly deferred work

- auxiliary covariates and predictor weighting;
- unit intercept shifts;
- missing/unbalanced panels;
- relaxed or negative weights;
- uncertainty and staggered robustness/suite integration;
- parallelism and allocation optimization.

## Open decisions

1. Whether intercepts remain opt-in or become recommended after validation.
2. Whether to add unit-period and cohort-weighted overall ATT alternatives.
3. Whether ridge should scale by treated-unit count across panels.
4. Which `augsynth` release and tolerance define frozen fixtures.
