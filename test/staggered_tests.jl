function staggered_tests(; plot=true)
  @testset "Estimator protocol and staggered adoption" begin
    classic, _ = DataGenerator.generate_synthetic_data(K=2, J=4, T_pre=6, seed=73)
    classic_fit = solve(classic)
    @test estimator_data(classic_fit) === classic.data
    @test donor_weights(classic_fit) === classic_fit.W
    @test predictor_weights(classic_fit) === classic_fit.V
    @test estimator_name(classic_fit) === :classic
    @test objective_value(classic_fit) == classic_fit.mspe
    @test ismissing(solver_metadata(classic_fit).termination_status)

    outcomes = [
      1.0 2.0 3.0 4.0
      2.0 3.0 4.0 5.0
      4.0 4.0 5.0 6.0
      5.0 5.0 6.0 7.0
      6.0 7.0 7.0 8.0
      7.0 8.0 8.0 9.0
    ]
    panel = StaggeredSyntheticControlPanelData(
      outcomes, [:early, :late, :never, :latest], 1:6,
      Union{Nothing,Int}[3, 5, nothing, 6],
    )
    problem = StaggeredSyntheticControlProblem(
      panel; event_time_horizon=1, pooling=0.5, pre_periods=2,
    )
    @test problem.donor_masks[:, 1] == Bool[false, true, true, true]
    @test problem.donor_masks[:, 2] == Bool[false, false, true, false]
    @test problem.donor_masks[:, 3] == Bool[false, false, true, false]

    result = solve(problem)
    @test result isa StaggeredSyntheticControlResult
    @test estimator_data(result) === panel
    @test estimator_name(result) === :partially_pooled_staggered
    @test donor_weights(result) === result.weights
    @test predictor_weights(result) === nothing
    @test result.support_counts == [3, 2]
    @test result.event_time == [0, 1]
    @test result.overall_att ≈ sum(result.att) / 2
    @test all(isfinite, result.att)
    @test all(column -> sum(result.weights[:, column]) ≈ 1, axes(result.weights, 2))
    @test all(result.weights[.!result.donor_masks] .== 0)
    @test objective_value(result) == result.diagnostics.objective
    @test solver_metadata(result).iteration_count == result.diagnostics.iterations
    @test event_time_att(result).support_count == [3, 2]
    @test overall_att(result) == result.overall_att

    separate = solve(StaggeredSyntheticControlProblem(
      panel; event_time_horizon=1, pooling=0.0, pre_periods=2,
    ))
    pooled = solve(StaggeredSyntheticControlProblem(
      panel; event_time_horizon=1, pooling=1.0, pre_periods=2,
    ))
    @test isfinite(separate.diagnostics.objective)
    @test isfinite(pooled.diagnostics.objective)
    @test_throws UndefKeywordError StaggeredSyntheticControlProblem(panel; event_time_horizon=1)
    all_treated_panel = StaggeredSyntheticControlPanelData(
      outcomes, [:early, :late, :middle, :latest], 1:6,
      Union{Nothing,Int}[3, 5, 4, 6],
    )
    @test_throws ArgumentError StaggeredSyntheticControlProblem(
      all_treated_panel; event_time_horizon=3, pooling=0.5,
    )

    @test_throws ArgumentError StaggeredSyntheticControlPanelData(
      outcomes, [:early, :late, :never, :latest], [1, 3, 2, 4, 5, 6],
      Union{Nothing,Int}[3, 5, nothing, 6],
    )

    long_panel = (
      unit=repeat([:early, :late, :never, :latest], inner=6),
      time=repeat(1:6, 4),
      outcome=vec(outcomes),
      treated=vcat(
        [false, false, true, true, true, true],
        [false, false, false, false, true, true],
        fill(false, 6),
        [false, false, false, false, false, true],
      ),
    )
    table_problem = from_table(
      long_panel; unit=:unit, time=:time, outcome=:outcome, treatment=:treated,
      event_time_horizon=1, pooling=0.5, pre_periods=2,
    )
    table_result = solve(table_problem)
    @test Tables.columnnames(staggered_weights(table_result)) ==
      (:treated_unit, :adoption_time, :donor, :donor_adoption_time, :weight)
    @test Tables.columnnames(staggered_paths(table_result)) ==
      (:treated_unit, :adoption_time, :time, :event_time, :actual, :synthetic, :gap)
    @test Tables.columnnames(event_time_att(table_result)) ==
      (:event_time, :att, :support_count)
    @test length(staggered_paths(table_result).gap) == 5

    if plot
      event_figure = eventstudyplot(result)
      cohort_figure = cohortplot(result)
      path_figure = staggeredpathplot(result)
      @test event_figure isa Makie.FigureAxisPlot
      @test cohort_figure isa Makie.FigureAxisPlot
      @test path_figure isa Makie.FigureAxisPlot
    end
  end
end
