@testset "QR" begin
    rng = MersenneTwister(1)
    pred = repeat(rand(rng, 50); inner=2)
    obs = 2 .* pred .+ repeat([-0.5, 1.5], 50)
    W = [2.0 2.0; -0.5 1.5]

    prob = [0.25, 0.75]
    model = QR(100, 1, prob)
    train(model, pred, obs)
    
    @test getweights(model) ≈ W
    @test getquantprob(model) == [0.25, 0.75]
    
    expected = [-2.5, -0.5]
    @test predict(model, -1, prob) ≈ expected
    @test predict(model, [-1], prob) ≈ expected
    @test predict(model, -1) ≈ expected
    @test predict(model, [-1]) ≈ expected
    @test predict(model, -1, 0.25) ≈ expected[1]
    @test predict(model, [-1], 0.25) ≈ expected[1]
    @test predict(model, -1, 0.75) ≈ expected[2]
    @test predict(model, [-1], 0.75) ≈ expected[2]

    pred_ = [pred; rand(rng, 50)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:qr, window=100, quantiles=[0.25, 0.75], retrain=0)

    quantiles = Matrix{Float64}(undef, 50, 2)
    quantiles2 = similar(quantiles)
    quantiles3 = similar(quantiles)

    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], prob)
        predict!(model, @view(quantiles2[i, :]), pred_[100+i])
        predict!(model, @view(quantiles3[i, :]), [pred_[100+i]], prob)
    end

    @test quantiles ≈ viewpred(qf)
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3

    pred = rand(rng, 100, 2)
    obs = pred*[-2, 1] .+ 0.5
    W = [-2.; 1.; 0.5]

    model = QR(size(pred)..., 0.5)
    train(model, pred, obs)
    @test getweights(model) ≈ W

    model = iQR(size(pred)..., 0.5)
    train(model, pred, obs)
    @test getweights(model)[1, 1] ≈ 0.0 atol=1e-8
    @test getweights(model)[2, 1] > 0

    pred_ = [pred; rand(rng, 50, 2)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:iqr, window=100, quantiles=0.5, retrain=0)

    @test getquantprob(model) == [0.5]

    median = Matrix{Float64}(undef, 50, 1)

    for i in 1:50
        predict!(model, @view(median[i, :]), pred_[100+i, :])
    end

    @test median ≈ viewpred(qf)
end

@testset "QR optimization failure" begin
    x = collect(1.0:10.0)
    y = [2., 4., 1., 5., 8., 3., 6., 7., 12., 9.]
    for M in (QR, iQR)
        model = M(10, 1, [0.25, 0.75])
        train(model, x, y)
        weights = getweights(model)
        PostForecasts.JuMP.set_attribute(model.lpmodel, "presolve", "off")
        PostForecasts.JuMP.set_attribute(model.lpmodel, "simplex_iteration_limit", 0)
        @test_throws "QR failed to fit quantile 0.25" train(model, x, reverse(y))
        @test getweights(model) == weights
    end
end

@testset "Float32 quantile regression" begin
    rng = MersenneTwister(32)
    X = randn(rng, Float32, 60, 2)
    y = X * Float32[2, 1] + randn(rng, Float32, 60)
    levels = Float32[0.25, 0.5, 0.75]
    input = Float32[0.4, -0.3]
    for M in (QR, iQR, LassoQR, SQR, iSQR)
        model = M(Float32, 60, 2, levels)
        reference = M(Float64, 60, 2, levels)
        train(model, X, y)
        train(reference, Float64.(X), Float64.(y))
        @test getweights(model) isa Matrix{Float32}
        @test getquantprob(model) isa Vector{Float32}
        @test predict(model, input, 0.5) isa Float32
        predictions = predict(model, input)
        @test predictions isa Vector{Float32}
        @test predictions ≈ predict(reference, input) atol=1e-4
        output = similar(predictions)
        predict!(model, output, input)
        @test output == predictions
        if M === LassoQR
            @test getlambdas(model) isa Vector{Float32}
        end
        train(model, Float64.(X), Float64.(y))
        @test predict(model, input) ≈ predictions atol=1e-4
    end
end
