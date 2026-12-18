@testset "Shapley values" begin
    rng = MersenneTwister(12)
    obs = rand(rng, 100)
    pred = copy(obs)
    err = randn(rng, 100)
    pred2 = obs + err
    loss = mean(abs.(err))
    pf = PointForecasts(pred, obs)
    pf2 = PointForecasts(pred2, obs)
    shapvals = shapley([pf, pf2], average, (x -> -mae(x)[1]))
    shapvals2 = shapley([PointForecasts(pred, obs), PointForecasts(pred2, obs)], average, (x -> -mae(x)[1]), 0.0)
    @test shapvals[1] ≈ loss/4
    @test shapvals[2] ≈ -loss/4
    @test shapvals2[1] ≈ shapvals[1] - mae(pf)[1]/2
    @test shapvals2[2] ≈ shapvals[2] - mae(pf2)[1]/2
end

@testset "Shapley singleton aggregation" begin
    fs = [PointForecasts([i i+2], [0.0]) for i in 1.0:3.0]
    payoff = f -> -mean(mse(f))
    @test shapley(fs[1:1], average, payoff, 0.0) == [-4.0]

    baseline = -10.0
    values = shapley(fs, average, payoff, baseline)
    @test sum(values) ≈ payoff(average(fs)) - baseline
    singletons = [payoff(average([f])) for f in fs]
    @test shapley(fs, average, payoff) ≈ values .- (singletons .- baseline) ./ length(fs)
end

@testset "Shapley individual quantile forecasts" begin
    qfs = [QuantForecasts([0.0 2.0], [1.0]), QuantForecasts([2.0 4.0], [1.0])]
    payoff = f -> -mean(pinball(f))
    for agg in (qaverage, paverage)
        a, b = payoff.(qfs)
        both = payoff(agg(qfs))
        expected = [(both - b) / 2, (both - a) / 2]
        @test shapley(qfs, agg, payoff) ≈ expected
        @test shapley(qfs, agg, payoff, 0.0) ≈ expected .+ [a, b] ./ 2
    end
end
