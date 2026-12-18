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

@testset "Regression precision" begin
    rng = MersenneTwister(32)
    for F in (Float16, Float32)
        X = F.(randn(rng, 60, 2))
        y = F.(2X[:, 1] + X[:, 2] + randn(rng, 60))
        input = F[0.4, -0.3]
        for M in (QR, iQR, LassoQR, SQR, iSQR)
            levels = F[0.25, 0.5, 0.75]
            model = M(60, 2, levels)
            train(model, X, y)
            @test getweights(model) isa Matrix{Float64}
            @test getquantprob(model) isa Vector{Float64}
            @test predict(model, input, 0.5) isa Float64
            predictions = predict(model, input)
            @test predictions isa Vector{Float64}
            output = similar(levels)
            predict!(model, output, input)
            @test output == F.(predictions)
            if M === LassoQR
                @test getlambdas(model) isa Vector{Float64}
            end
            train(model, Float64.(X), Float64.(y))
            @test predict(model, Float64.(input)) ≈ predictions
        end
    end
end

@testset "Regression probability matching" begin
    for M in (QR, LassoQR, SQR)
        levels = Float32[0.9, 0.9001]
        model = M(8, 1, levels)
        train(model, zeros(8), collect(1.:8.))
        model.W[end, :] .= [1, 2]
        fitted = predict(model, 0)
        @test fitted[1] < fitted[2]
        @test predict(model, 0, levels) == fitted
        @test predict(model, 0, levels[2]) == fitted[2]
        @test predict(model, 0, 0.9) == fitted[1]
        output = zeros(1)
        predict!(model, output, 0, [0.9001])
        @test only(output) == fitted[2]
        @test_throws ArgumentError predict!(model, output, 0, [0.8])
        @test_throws ArgumentError predict!(model, output, 0, levels)
        reverse_model = M(8, 1, [0.9, 0.9001])
        train(reverse_model, zeros(8), collect(1.:8.))
        @test predict(reverse_model, 0, levels) == predict(reverse_model, 0)
        @test_throws ArgumentError predict(reverse_model, 0, 0.9002)
        @test_throws ArgumentError predict(model, 0, 0.8)
        @test_throws ArgumentError M(8, 1, Float64[])
        @test_throws ArgumentError M(8, 1, prevfloat(big"1.0"))
    end
end
