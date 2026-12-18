"""
    estimator_data(problem_or_fit)

Return the estimator's aligned fitting data. Classic and penalized SCM use
[`SyntheticControlData`](@ref). This accessor is the identity boundary used
to validate that a fit belongs to a problem.

# Examples

```julia
problem = SyntheticControlProblem([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                                  [0.0 2.0], ["x"], ["a", "b"], "t")
estimator_data(problem) === problem.data
```
"""
estimator_data(problem::SyntheticControlProblem) = problem.data
estimator_data(fit::SyntheticControlResult) = fit.data
estimator_data(problem::PenalizedSyntheticControlProblem) = problem.data
estimator_data(fit::PenalizedSyntheticControlResult) = fit.data

"""
    donor_weights(fit)

Return the stored donor weights without copying or normalizing them.

# Examples

```julia
problem = SyntheticControlProblem([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                                  [0.0 2.0], ["x"], ["a", "b"], "t")
donor_weights(problem.result) === problem.result.W
```
"""
donor_weights(fit::SyntheticControlResult) = fit.W
donor_weights(fit::PenalizedSyntheticControlResult) = fit.W

"""
    predictor_weights(fit)

Return stored predictor weights, or `nothing` when the estimator does not
estimate them. The returned vector is not copied.

# Examples

```julia
problem = SyntheticControlProblem([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                                  [0.0 2.0], ["x"], ["a", "b"], "t")
predictor_weights(problem.result) === problem.result.V
```
"""
predictor_weights(fit::SyntheticControlResult) = fit.V
predictor_weights(::PenalizedSyntheticControlResult) = nothing

"""
    estimator_name(fit)

Return the stable symbolic estimator name used by diagnostics and reports.

# Examples

```julia
problem = SyntheticControlProblem([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                                  [0.0 2.0], ["x"], ["a", "b"], "t")
estimator_name(problem.result) == :classic
```
"""
estimator_name(::SyntheticControlResult) = :classic
estimator_name(::PenalizedSyntheticControlResult) = :penalized

"""
    objective_value(fit)

Return the stored scalar objective used by the estimator. Throws no errors
and does not recalculate the objective.

# Examples

```julia
data = SyntheticControlData([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                            [0.0 2.0], ["x"], ["a", "b"], "t")
objective_value(SyntheticControl.SyntheticControlResult(data, [0.5, 0.5], [1.0], 0.0)) == 0.0
```
"""
objective_value(fit::SyntheticControlResult) = fit.mspe
objective_value(fit::PenalizedSyntheticControlResult) = fit.objective

"""
    solver_metadata(fit)

Return stable solver metadata as a named tuple. Metadata not retained by a
fit is represented as typed `missing`; this accessor never infers it.

# Examples

```julia
problem = SyntheticControlProblem([1.0], [1.0], reshape([0.0, 2.0], 1, 2),
                                  [0.0 2.0], ["x"], ["a", "b"], "t")
ismissing(solver_metadata(problem.result).termination_status)
```
"""
solver_metadata(::SyntheticControlResult) = (
  success=missing::Missing,
  termination_status=missing::Missing,
  iteration_count=missing::Missing,
  runtime_seconds=missing::Missing,
  objective_evaluations=missing::Missing,
)

solver_metadata(::PenalizedSyntheticControlResult) = (
  success=missing::Missing,
  termination_status=missing::Missing,
  iteration_count=missing::Missing,
  runtime_seconds=missing::Missing,
  objective_evaluations=missing::Missing,
)

supports_predictor_diagnostics(::Any) = false
supports_predictor_diagnostics(::SyntheticControlResult) = true
supports_predictor_diagnostics(::PenalizedSyntheticControlResult) = true
supports_single_treated_path(::Any) = false
supports_single_treated_path(::SyntheticControlResult) = true
supports_single_treated_path(::PenalizedSyntheticControlResult) = true
supports_refitting(::Any) = false
supports_refitting(::SyntheticControlProblem) = true
supports_refitting(::PenalizedSyntheticControlProblem) = true
supports_specification_sensitivity(problem) = supports_refitting(problem)

function _rebuild_problem(template::SyntheticControlProblem{T}, data::SyntheticControlData{T}; retained_predictors=nothing) where {T}
  problem = SyntheticControlProblem(
    data;
    target_mspe=template.target_mspe,
    min_relative_mspe_improvement=template.min_relative_mspe_improvement,
  )
  starts = if retained_predictors === nothing
    copy(template.starts)
  else
    _projected_predictor_starts(template, retained_predictors, T)
  end
  problem.starts = starts
  problem.nstarts = size(starts, 2)
  problem.inner_caches = [InnerWeightCache(data) for _ in 1:problem.nstarts]
  problem.search_results = OuterSearchResults(
    Matrix{T}(undef, length(data.predictor_names), problem.nstarts),
    Matrix{T}(undef, length(data.donor_ids), problem.nstarts),
    Vector{T}(undef, problem.nstarts),
  )
  return problem
end

function _rebuild_problem(template::PenalizedSyntheticControlProblem{T}, data::SyntheticControlData{T}; retained_predictors=nothing) where {T}
  return PenalizedSyntheticControlProblem(data; lambda=template.lambda)
end

function _validate_problem_fit(problem, fit)
  estimator_data(fit) === estimator_data(problem) || throw(ArgumentError(
    "problem and solution must reference the same estimator data"
  ))
  all(isfinite, donor_weights(fit)) || throw(ArgumentError("solution donor weights must be finite"))
  isfinite(objective_value(fit)) || throw(ArgumentError("solution appears unsolved or has a non-finite objective"))
  return nothing
end
