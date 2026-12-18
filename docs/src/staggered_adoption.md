# Staggered Adoption

Partially pooled staggered synthetic control jointly fits one simplex of
donor weights for every treated unit. Treatment starts in the adoption period,
which is event time zero.

```jldoctest staggered
julia> using SyntheticControl, CommonSolve, Tables

julia> panel = (
           unit=repeat([:early, :late, :never], inner=5),
           time=repeat(1:5, 3),
           outcome=[1., 2, 4, 5, 6, 2, 3, 4, 6, 7, 3, 4, 5, 6, 7],
           treated=[false, false, true, true, true,
                    false, false, false, true, true,
                    false, false, false, false, false],
       );

julia> problem = from_table(
           panel; unit=:unit, time=:time, outcome=:outcome,
           treatment=:treated, event_time_horizon=1, pooling=0.5,
       );

julia> result = solve(problem);

julia> event_time_att(result).event_time
2-element Vector{Int64}:
 0
 1

julia> Tables.columnnames(staggered_weights(result))
(:treated_unit, :adoption_time, :donor, :donor_adoption_time, :weight)
```

## Estimands and support

For treated unit (j), adoption index (A_j), and event time (k\geq0),
the stored effect is

```math
\widehat\tau_{jk}=Y_{A_j+k,j}-\sum_i\gamma_{ij}Y_{A_j+k,i}.
```

The event-time ATT averages this quantity over treated units for which
`A_j + k` is observed. Support may therefore shrink with event time. The
overall ATT is the unweighted mean of supported event-time ATTs, not a pooled
unit-period average.

## Donor eligibility

For a requested horizon (K), the donor pool is fixed before fitting:

```math
\mathcal D_j(K)=\{i\ne j:A_i>A_j+K\},
```

where a never-treated unit has (A_i=\infty). Thus both never-treated and
clean not-yet-treated units can donate, but a unit treated anywhere in the
evaluation horizon cannot. The strict inequality makes treatment in the final
evaluation period ineligible.

## Partially pooled objective

Let (r_{j\ell}(\Gamma)) be the lag-ℓ pre-treatment residual for treated
unit (j), (J) the treated-unit count, (L_j) its fitting history, and
(L=\max_j L_j). The implementation uses

```math
q_{\mathrm{sep}}^2(\Gamma)=\frac1J\sum_j\frac1{L_j}
\sum_{\ell=1}^{L_j}r_{j\ell}(\Gamma)^2,
```

```math
q_{\mathrm{pool}}^2(\Gamma)=\frac1L\sum_{\ell=1}^{L}
\left(\frac1J\sum_{j:L_j\geq\ell}r_{j\ell}(\Gamma)\right)^2.
```

First, the separate problem is solved to obtain `Γsep`. The requested solve
minimizes

```math
(1-\nu)\frac{q_{\mathrm{sep}}^2(\Gamma)}
{q_{\mathrm{sep}}^2(\Gamma^{\mathrm{sep}})}+
\nu\frac{q_{\mathrm{pool}}^2(\Gamma)}
{q_{\mathrm{pool}}^2(\Gamma^{\mathrm{sep}})}+
\lambda\lVert\Gamma\rVert_F^2,
```

subject to one eligible-donor simplex per treated unit. `pooling=0` and
`pooling=1` are supported endpoints and ν must always be supplied explicitly.
When an active normalization scale is numerically zero, zero loss has value
zero and positive loss has value `Inf`; this preserves the perfect-fit
restriction instead of adding an undocumented denominator constant.

The core estimator currently balances lagged outcomes. Auxiliary covariates,
unit intercept shifts, uncertainty, and staggered robustness refits are
explicitly deferred.

## Reporting and plotting

[`staggered_weights`](@ref), [`staggered_paths`](@ref), and
[`event_time_att`](@ref) return stable Tables.jl-compatible column tables.
[`eventstudyplot`](@ref), [`cohortplot`](@ref), and
[`staggeredpathplot`](@ref) consume only fields stored in the result.
