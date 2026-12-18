"""
    StaggeredSyntheticControlPanelData(outcomes, unit_ids, time, adoption_times)

Store a balanced staggered-adoption panel. `outcomes` is a `T × N` finite
floating-point matrix, `unit_ids` and `time` identify its columns and rows,
and each adoption time is either an observed time value or `nothing` for a
never-treated unit. Times must be unique and strictly increasing; identifiers
must be unique. Treatment begins in the adoption period.

# Examples

```julia
panel = StaggeredSyntheticControlPanelData(
  [1.0 2.0 3.0; 1.1 2.1 3.1; 1.2 2.2 3.2],
  ["a", "b", "c"], 1:3, Union{Nothing,Int}[2, 3, nothing],
)
panel.adoption_indices == Union{Nothing,Int}[2, 3, nothing]
```
"""
struct StaggeredSyntheticControlPanelData{T<:AbstractFloat,UI,TT}
  outcomes::Matrix{T}
  unit_ids::Vector{UI}
  time::Vector{TT}
  adoption_times::Vector{Union{Nothing,TT}}
  adoption_indices::Vector{Union{Nothing,Int}}
  treated_indices::Vector{Int}
  never_treated_indices::Vector{Int}
end

function StaggeredSyntheticControlPanelData(
  outcomes::AbstractMatrix{T}, unit_ids, time, adoption_times
) where {T<:AbstractFloat}
  n_periods, n_units = size(outcomes)
  length(unit_ids) == n_units || throw(DimensionMismatch("unit_ids must match outcome columns"))
  length(time) == n_periods || throw(DimensionMismatch("time must match outcome rows"))
  length(adoption_times) == n_units || throw(DimensionMismatch("adoption_times must match outcome columns"))
  n_periods > 1 || throw(ArgumentError("at least two time periods are required"))
  n_units > 1 || throw(ArgumentError("at least two units are required"))
  all(isfinite, outcomes) || throw(ArgumentError("outcomes contain Infs or NaNs"))
  units = collect(unit_ids)
  times = collect(time)
  length(unique(units)) == n_units || throw(ArgumentError("unit identifiers must be unique"))
  length(unique(times)) == n_periods || throw(ArgumentError("time values must be unique"))
  all(isless(times[index], times[index + 1]) for index in 1:(n_periods - 1)) ||
    throw(ArgumentError("time values must be strictly increasing"))
  UI = eltype(units)
  TT = eltype(times)
  typed_adoption = Vector{Union{Nothing,TT}}(undef, n_units)
  indices = Vector{Union{Nothing,Int}}(undef, n_units)
  treated = Int[]
  never = Int[]
  for unit in 1:n_units
    adoption = adoption_times[unit]
    if adoption === nothing || ismissing(adoption)
      typed_adoption[unit] = nothing
      indices[unit] = nothing
      push!(never, unit)
    else
      position = findfirst(isequal(adoption), times)
      position === nothing && throw(ArgumentError("every non-missing adoption time must be observed"))
      position > 1 || throw(ArgumentError("treated units need at least one pre-treatment period"))
      typed_adoption[unit] = times[position]
      indices[unit] = position
      push!(treated, unit)
    end
  end
  isempty(treated) && throw(ArgumentError("at least one treated unit is required"))
  return StaggeredSyntheticControlPanelData{T,UI,TT}(
    Matrix(outcomes), UI[units...], TT[times...], typed_adoption, indices, treated, never,
  )
end

"""
    StaggeredUnitResult

Stored synthetic-control path and diagnostics for one treated unit. Event
time zero is the first treated period. Donor indices and weights describe the
fixed horizon-specific donor pool and are stored without recalculation.

# Examples

```julia
isdefined(SyntheticControl, :StaggeredUnitResult)
```
"""
struct StaggeredUnitResult{T<:AbstractFloat,UI,TT}
  unit_id::UI
  adoption_time::TT
  donor_indices::Vector{Int}
  donor_ids::Vector{UI}
  weights::Vector{T}
  event_time::Vector{Int}
  time::Vector{TT}
  actual::Vector{T}
  synthetic::Vector{T}
  gap::Vector{T}
  pre_rmspe::T
end

"""
    StaggeredFitDiagnostics

Optimization and fit diagnostics retained by a staggered SCM result. Losses
are the squared separate and pooled pre-treatment discrepancies before
normalization.

# Examples

```julia
isdefined(SyntheticControl, :StaggeredFitDiagnostics)
```
"""
struct StaggeredFitDiagnostics{T<:AbstractFloat}
  converged::Bool
  iterations::Int
  objective::T
  separate_loss::T
  pooled_loss::T
  separate_scale::T
  pooled_scale::T
  projected_gradient_norm::T
end

"""
    StaggeredSyntheticControlResult

Result of partially pooled staggered SCM. `att` contains actual-minus-
synthetic effects for event times `0:event_time_horizon`; `support_counts`
records the treated units observed at each event time, and `overall_att` is
the equal-weighted mean of supported event-time effects.

# Examples

```julia
isdefined(SyntheticControl, :StaggeredSyntheticControlResult)
```
"""
struct StaggeredSyntheticControlResult{T<:AbstractFloat,UI,TT}
  data::StaggeredSyntheticControlPanelData{T,UI,TT}
  weights::Matrix{T}
  treated_indices::Vector{Int}
  donor_masks::BitMatrix
  event_time::Vector{Int}
  att::Vector{T}
  support_counts::Vector{Int}
  overall_att::T
  unit_results::Vector{StaggeredUnitResult{T,UI,TT}}
  pooling::T
  ridge::T
  diagnostics::StaggeredFitDiagnostics{T}
end

"""
    StaggeredSyntheticControlProblem(panel; event_time_horizon, pooling,
                                     pre_periods=nothing, ridge=0,
                                     max_iterations=10_000, tolerance=sqrt(eps(T)))

Define partially pooled SCM for a staggered-adoption panel. `pooling` is the
required value ν in `[0,1]`; zero fits units separately and one uses only the
pooled discrepancy. Donors are fixed for the entire horizon: unit `i` may
donate to treated unit `j` only when it is never treated or adopts strictly
after `j`'s adoption plus `event_time_horizon` observed periods. `pre_periods`
selects the most recent positive number of pre-treatment observations, or all
available observations when `nothing`. `ridge` must be non-negative.

# Examples

```julia
panel = StaggeredSyntheticControlPanelData(
  [1.0 2.0 3.0; 1.1 2.1 3.1; 1.2 2.2 3.2; 1.3 2.3 3.3],
  ["a", "b", "c"], 1:4, Union{Nothing,Int}[2, 3, nothing],
)
problem = StaggeredSyntheticControlProblem(panel; event_time_horizon=1, pooling=0.5)
problem.event_time_horizon == 1
```
"""
struct StaggeredSyntheticControlProblem{T<:AbstractFloat,UI,TT}
  data::StaggeredSyntheticControlPanelData{T,UI,TT}
  event_time_horizon::Int
  pooling::T
  pre_periods::Union{Nothing,Int}
  ridge::T
  max_iterations::Int
  tolerance::T
  treated_indices::Vector{Int}
  donor_masks::BitMatrix
  pre_indices::Vector{Vector{Int}}
end

function StaggeredSyntheticControlProblem(
  panel::StaggeredSyntheticControlPanelData{T,UI,TT};
  event_time_horizon::Integer,
  pooling::Real,
  pre_periods::Union{Nothing,Integer}=nothing,
  ridge::Real=zero(T),
  max_iterations::Integer=10_000,
  tolerance::Real=sqrt(eps(T)),
) where {T,UI,TT}
  event_time_horizon >= 0 || throw(ArgumentError("event_time_horizon must be non-negative"))
  0 <= pooling <= 1 || throw(ArgumentError("pooling must be between zero and one"))
  ridge >= 0 || throw(ArgumentError("ridge must be non-negative"))
  pre_periods === nothing || pre_periods > 0 || throw(ArgumentError("pre_periods must be positive"))
  max_iterations > 0 || throw(ArgumentError("max_iterations must be positive"))
  tolerance > 0 || throw(ArgumentError("tolerance must be positive"))
  n_units = length(panel.unit_ids)
  treated = copy(panel.treated_indices)
  donor_masks = falses(n_units, length(treated))
  pre = Vector{Vector{Int}}(undef, length(treated))
  for (column, treated_unit) in pairs(treated)
    adoption = panel.adoption_indices[treated_unit]::Int
    first_pre = pre_periods === nothing ? 1 : max(1, adoption - Int(pre_periods))
    pre[column] = collect(first_pre:(adoption - 1))
    for donor in 1:n_units
      donor == treated_unit && continue
      donor_adoption = panel.adoption_indices[donor]
      donor_masks[donor, column] = donor_adoption === nothing ||
        donor_adoption > adoption + event_time_horizon
    end
    any(donor_masks[:, column]) || throw(ArgumentError(
      "treated unit $(panel.unit_ids[treated_unit]) has no donor eligible over the requested horizon"
    ))
  end
  return StaggeredSyntheticControlProblem{T,UI,TT}(
    panel, Int(event_time_horizon), T(pooling),
    pre_periods === nothing ? nothing : Int(pre_periods), T(ridge),
    Int(max_iterations), T(tolerance), treated, donor_masks, pre,
  )
end

function _project_simplex!(values::Vector{T}) where {T}
  ordered = sort(values; rev=true)
  cumulative = zero(T)
  rho = 0
  theta = zero(T)
  for index in eachindex(ordered)
    cumulative += ordered[index]
    candidate = (cumulative - one(T)) / T(index)
    if ordered[index] > candidate
      rho = index
      theta = candidate
    end
  end
  rho > 0 || throw(ArgumentError("simplex projection failed"))
  @inbounds for index in eachindex(values)
    values[index] = max(values[index] - theta, zero(T))
  end
  return values
end

function _project_staggered!(weights, masks)
  for column in axes(weights, 2)
    eligible = findall(masks[:, column])
    projected = weights[eligible, column]
    _project_simplex!(projected)
    weights[:, column] .= zero(eltype(weights))
    weights[eligible, column] .= projected
  end
  return weights
end

function _staggered_losses_gradient!(gradient, weights, problem; separate_coefficient, pooled_coefficient, ridge)
  panel = problem.data
  outcomes = panel.outcomes
  n_treated = length(problem.treated_indices)
  max_pre = maximum(length, problem.pre_indices)
  residuals = zeros(eltype(weights), max_pre, n_treated)
  separate = zero(eltype(weights))
  fill!(gradient, zero(eltype(gradient)))
  for column in 1:n_treated
    treated = problem.treated_indices[column]
    indices = problem.pre_indices[column]
    for lag in 1:length(indices)
      period = indices[end - lag + 1]
      residual = outcomes[period, treated] - dot(outcomes[period, :], weights[:, column])
      residuals[lag, column] = residual
      separate += residual * residual / (n_treated * length(indices))
      factor = -2 * separate_coefficient * residual / (n_treated * length(indices))
      for donor in axes(weights, 1)
        problem.donor_masks[donor, column] || continue
        gradient[donor, column] += factor * outcomes[period, donor]
      end
    end
  end
  pooled = zero(eltype(weights))
  for lag in 1:max_pre
    mean_residual = zero(eltype(weights))
    for column in 1:n_treated
      lag <= length(problem.pre_indices[column]) && (mean_residual += residuals[lag, column] / n_treated)
    end
    pooled += mean_residual * mean_residual / max_pre
    factor = -2 * pooled_coefficient * mean_residual / (max_pre * n_treated)
    for column in 1:n_treated
      lag <= length(problem.pre_indices[column]) || continue
      period = problem.pre_indices[column][end - lag + 1]
      for donor in axes(weights, 1)
        problem.donor_masks[donor, column] || continue
        gradient[donor, column] += factor * outcomes[period, donor]
      end
    end
  end
  if ridge > 0
    for index in eachindex(weights)
      gradient[index] += 2 * ridge * weights[index]
    end
  end
  return separate, pooled
end

function _normalized_component(loss, scale, coefficient)
  coefficient == zero(coefficient) && return zero(loss)
  if scale > eps(typeof(scale))
    return coefficient * loss / scale
  end
  return loss <= eps(typeof(loss)) ? zero(loss) : oftype(loss, Inf)
end

function _optimize_staggered(problem, initial; separate_scale=one(eltype(initial)), pooled_scale=one(eltype(initial)), pooling=zero(eltype(initial)), ridge=zero(eltype(initial)))
  T = eltype(initial)
  weights = copy(initial)
  gradient = similar(weights)
  candidate = similar(weights)
  candidate_gradient = similar(weights)
  sepcoef = pooling < one(T) && separate_scale > eps(T) ? (one(T) - pooling) / separate_scale : zero(T)
  poolcoef = pooling > zero(T) && pooled_scale > eps(T) ? pooling / pooled_scale : zero(T)
  step = one(T)
  converged = false
  projected_norm = T(Inf)
  iterations = 0
  separate = pooled = zero(T)
  for iteration in 1:problem.max_iterations
    iterations = iteration
    separate, pooled = _staggered_losses_gradient!(gradient, weights, problem;
      separate_coefficient=sepcoef, pooled_coefficient=poolcoef, ridge=ridge)
    objective = _normalized_component(separate, separate_scale, one(T) - pooling) +
      _normalized_component(pooled, pooled_scale, pooling) + ridge * sum(abs2, weights)
    accepted = false
    local_step = step
    while local_step > eps(T)
      candidate .= weights .- local_step .* gradient
      _project_staggered!(candidate, problem.donor_masks)
      candidate_separate, candidate_pooled = _staggered_losses_gradient!(candidate_gradient, candidate, problem;
        separate_coefficient=sepcoef, pooled_coefficient=poolcoef, ridge=ridge)
      candidate_objective = _normalized_component(candidate_separate, separate_scale, one(T) - pooling) +
        _normalized_component(candidate_pooled, pooled_scale, pooling) + ridge * sum(abs2, candidate)
      if candidate_objective <= objective + sqrt(eps(T))
        accepted = true
        break
      end
      local_step /= T(2)
    end
    accepted || break
    gradient .= candidate .- candidate_gradient
    _project_staggered!(gradient, problem.donor_masks)
    projected_norm = maximum(abs, gradient .- candidate)
    weights .= candidate
    step = min(local_step * T(1.2), T(10))
    if projected_norm <= problem.tolerance
      converged = true
      break
    end
  end
  separate, pooled = _staggered_losses_gradient!(gradient, weights, problem;
    separate_coefficient=sepcoef, pooled_coefficient=poolcoef, ridge=ridge)
  candidate .= weights .- gradient
  _project_staggered!(candidate, problem.donor_masks)
  projected_norm = maximum(abs, candidate .- weights)
  return weights, separate, pooled, iterations, converged, projected_norm
end

"""
    solve(problem::StaggeredSyntheticControlProblem)

Fit the separate reference solution and then the requested normalized
partially pooled objective. Returns a `StaggeredSyntheticControlResult` and
registers its originating problem. The solve mutates no panel inputs.

# Examples

```julia
panel = StaggeredSyntheticControlPanelData(
  [1.0 2.0 3.0; 1.1 2.1 3.1; 1.2 2.2 3.2; 1.3 2.3 3.3],
  ["a", "b", "c"], 1:4, Union{Nothing,Int}[2, 3, nothing],
)
result = solve(StaggeredSyntheticControlProblem(panel; event_time_horizon=1, pooling=0.5))
length(result.unit_results) == 2
```
"""
function solve(problem::StaggeredSyntheticControlProblem{T,UI,TT}) where {T,UI,TT}
  n_units = length(problem.data.unit_ids)
  n_treated = length(problem.treated_indices)
  initial = zeros(T, n_units, n_treated)
  for column in 1:n_treated
    count = sum(problem.donor_masks[:, column])
    initial[problem.donor_masks[:, column], column] .= one(T) / T(count)
  end
  separate_weights, separate_scale, pooled_scale, _, _, _ = _optimize_staggered(
    problem, initial; pooling=zero(T), ridge=zero(T),
  )
  weights, separate, pooled, iterations, converged, projected_norm = _optimize_staggered(
    problem, separate_weights; separate_scale=separate_scale, pooled_scale=pooled_scale,
    pooling=problem.pooling, ridge=problem.ridge,
  )
  objective = _normalized_component(separate, separate_scale, one(T) - problem.pooling) +
    _normalized_component(pooled, pooled_scale, problem.pooling) +
    problem.ridge * sum(abs2, weights)
  event_time = collect(0:problem.event_time_horizon)
  effect_sums = zeros(T, length(event_time))
  support = zeros(Int, length(event_time))
  unit_results = StaggeredUnitResult{T,UI,TT}[]
  for column in 1:n_treated
    treated = problem.treated_indices[column]
    adoption = problem.data.adoption_indices[treated]::Int
    donor_indices = findall(problem.donor_masks[:, column])
    available = min(problem.event_time_horizon, size(problem.data.outcomes, 1) - adoption)
    unit_event = collect(0:available)
    periods = adoption .+ unit_event
    actual = problem.data.outcomes[periods, treated]
    synthetic = problem.data.outcomes[periods, :] * weights[:, column]
    gaps = actual .- synthetic
    for index in eachindex(gaps)
      effect_sums[index] += gaps[index]
      support[index] += 1
    end
    pre_residuals = [
      problem.data.outcomes[period, treated] - dot(problem.data.outcomes[period, :], weights[:, column])
      for period in problem.pre_indices[column]
    ]
    push!(unit_results, StaggeredUnitResult(
      problem.data.unit_ids[treated], problem.data.time[adoption], donor_indices,
      problem.data.unit_ids[donor_indices], weights[donor_indices, column], unit_event,
      problem.data.time[periods], actual, synthetic, gaps, sqrt(sum(abs2, pre_residuals) / length(pre_residuals)),
    ))
  end
  att = T[support[index] == 0 ? T(NaN) : effect_sums[index] / support[index] for index in eachindex(support)]
  supported = filter(isfinite, att)
  overall = sum(supported) / length(supported)
  diagnostics = StaggeredFitDiagnostics(
    converged, iterations, objective, separate, pooled, separate_scale, pooled_scale, projected_norm,
  )
  result = StaggeredSyntheticControlResult(
    problem.data, weights, copy(problem.treated_indices), copy(problem.donor_masks),
    event_time, att, support, overall, unit_results, problem.pooling, problem.ridge, diagnostics,
  )
  return _register_solution_problem!(result, problem)
end

"""
    event_time_att(result)

Return stored event times, ATT estimates, and support counts as a named tuple.

# Examples

```julia
isdefined(SyntheticControl, :event_time_att)
```
"""
event_time_att(result::StaggeredSyntheticControlResult) = (
  event_time=copy(result.event_time), att=copy(result.att), support_count=copy(result.support_counts),
)

"""
    overall_att(result)

Return the stored equal-event-time-weighted overall ATT.

# Examples

```julia
isdefined(SyntheticControl, :overall_att)
```
"""
overall_att(result::StaggeredSyntheticControlResult) = result.overall_att

estimator_data(problem::StaggeredSyntheticControlProblem) = problem.data
estimator_data(result::StaggeredSyntheticControlResult) = result.data
donor_weights(result::StaggeredSyntheticControlResult) = result.weights
predictor_weights(::StaggeredSyntheticControlResult) = nothing
estimator_name(::StaggeredSyntheticControlResult) = :partially_pooled_staggered
objective_value(result::StaggeredSyntheticControlResult) = result.diagnostics.objective
solver_metadata(result::StaggeredSyntheticControlResult) = (
  success=result.diagnostics.converged,
  termination_status=result.diagnostics.converged ? :converged : :max_iterations,
  iteration_count=result.diagnostics.iterations,
  runtime_seconds=missing,
  objective_evaluations=missing,
)
