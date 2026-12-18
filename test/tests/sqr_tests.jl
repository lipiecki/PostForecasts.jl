@testset "SQR" begin
    rng = MersenneTwister(2)
    pred = rand(rng, 100)
    obs = pred.*2 .+ 0.5 .+ 0.01*randn(rng, 100)
    
    prob = [0.25, 0.75]
    model = SQR(100, 1, prob)
    train(model, pred, obs)
    
    pred_ = [pred; rand(rng, 50)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:sqr, window=100, quantiles=[0.25, 0.75], retrain=0)

    quantiles = Matrix{Float64}(undef, 50, 2)
    quantiles2 = similar(quantiles)
    quantiles3 = similar(quantiles)

    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], prob)
        predict!(model, @view(quantiles2[i, :]), pred_[100+i])
        predict!(model, @view(quantiles3[i, :]), [pred_[100+i]], prob)
    end

    @test quantiles ≈ viewpred(qf) atol=1e-6
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3

    pred = rand(rng, 100, 2)
    obs = pred*[-2, 1] .+ 0.5 .+ 0.01*randn(rng, 100)
    
    model = SQR(size(pred)..., 0.5)
    train(model, pred, obs)
    @test getweights(model)[1, 1] < -0.5

    model = iSQR(size(pred)..., 0.5)
    train(model, pred, obs)
    @test getweights(model)[1, 1] ≈ 0.0 atol=1e-6
    @test getweights(model)[2, 1] > 0

    pred_ = [pred; rand(rng, 50, 2)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:isqr, window=100, quantiles=0.5, retrain=0)

    @test getquantprob(model) == [0.5]

    median = Matrix{Float64}(undef, 50, 1)

    for i in 1:50
        predict!(model, @view(median[i, :]), pred_[100+i, :])
    end

    @test median ≈ viewpred(qf) atol=1e-6
end

@testset "Regression standardization" begin
    x = collect(1.0:8.0)
    y = [2., 4., 1., 5., 8., 3., 6., 7.]
    for M in (LassoQR, SQR)
        model = M(8, 1, [0.25, 0.75])
        train(model, x, y)
        @test model.zmean ≈ [mean(x), mean(y)]
        @test model.zstd ≈ [std(x), std(y)]

        train(model, fill(0.1, 8), y)
        @test all(isfinite, predict(model, 0.1))

        train(model, x, fill(0.1, 8))
        @test predict(model, 10.0) == [0.1, 0.1]
        @test iszero(getweights(model))
    end
end

@testset "SQR smoothing fallback" begin
    @test_throws ArgumentError SQR(1, 1, 0.5)
    x = collect(1.0:10.0)
    y = [2., 4., 1., 5., 8., 3., 6., 7., 12., 9.]
    for M in (SQR, iSQR)
        m = M(10, 1, [0.25, 0.5, 0.75])
        train(m, x, x)
        @test predict(m, 12.0) ≈ fill(12.0, 3)
        train(m, x, [x[1:9]; 100.0])
        @test predict(m, 12.0, 0.5) ≈ 12.0
    end

    m = SQR(10, 1, 0.5; maxeval=3)
    @test_logs (:warn, r"SQR.*MAXEVAL_REACHED") train(m, x, y)
    @test getweights(m)[:, 1] == m.params
end

@testset "Regression solver failures and constant columns" begin
    x = collect(1.0:10.0)
    y = [2., 4., 1., 5., 8., 3., 6., 7., 12., 9.]
    for M in (LassoQR, SQR, iSQR)
        m = M(10, 2, 0.5)
        train(m, hcat(x, ones(10)), y)
        @test iszero(getweights(m)[2, 1])
        @test predict(m, [10., 1.]) == predict(m, [10., 100.])

        PostForecasts.JuMP.set_attribute(m.lpmodel, "presolve", "off")
        PostForecasts.JuMP.set_attribute(m.lpmodel, "simplex_iteration_limit", 0)
        @test_throws ErrorException train(m, hcat(x, reverse(y)), y)
    end
end
