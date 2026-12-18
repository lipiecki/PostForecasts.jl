@testset "LassoQR" begin
    rng = MersenneTwister(4)
    pred = rand(rng, 100, 2)
    obs = pred[:, 1].*0.8 + pred[:, 2].*0.2
    pred .= pred .+ randn(rng, size(pred))./10
    
    prob = [0.1, 0.9]

    qr = QR(100, 2, prob)
    lassoqr = LassoQR(100, 2, prob, nlambdas=1, minlambda=0.0)

    @test getquantprob(lassoqr) ≈ prob
    
    train(qr, pred, obs)
    train(lassoqr, pred, obs)
    
    input = rand(rng, 2)
    @test predict(qr, input, prob) ≈ predict(lassoqr, input, prob) atol=1e-7
    @test predict(qr, input) ≈ predict(lassoqr, input) atol=1e-7
    @test predict(qr, input, 0.1) ≈ predict(lassoqr, input, 0.1) atol=1e-7
    @test getlambdas(lassoqr) == zeros(length(prob))

    lassoqr = LassoQR(100, 2, prob, nlambdas=1, minlambda=1.01)
    train(lassoqr, pred, obs)
    @test getweights(lassoqr)[1:end-1, :] ≈ zeros(2, length(prob)) atol=1e-8

    lassoqr = LassoQR(100, 2, prob)
    train(lassoqr, pred, obs)
    lambdas = copy(getlambdas(lassoqr))
    @test length(lambdas) == length(prob)
    @test all(isfinite, lambdas)
    @test all(>(0), lambdas)
    getlambdas(lassoqr)[1] = -1
    @test getlambdas(lassoqr) == lambdas

    n, r = size(pred)
    fractions = exp.(range(0, log(get_hyperparam(:minlambda)), length=get_hyperparam(:nlambdas)))
    bic_penalty = log(r + 1)*log(n)/(2n)
    for (i, p) in enumerate(prob)
        candidate_lambdas = similar(fractions)
        bic = similar(fractions)
        for (j, fraction) in enumerate(fractions)
            candidate = LassoQR(n, r, p, nlambdas=1, minlambda=fraction)
            train(candidate, pred, obs)
            candidate_lambdas[j] = only(getlambdas(candidate))
            fitted = [predict(candidate, x, p) for x in eachrow(pred)]
            loss = only(pinball(QuantForecasts(fitted, obs, p)))
            active_weights = count(w -> abs(w) > 1e-8, getweights(candidate)[1:r, 1])
            bic[j] = log(loss) + bic_penalty*(active_weights + 1)
        end
        @test any((candidate_lambdas .≈ lambdas[i]) .& isapprox.(bic, minimum(bic), atol=1e-7))
    end

    pred_ = [pred; rand(rng, 50, 2)]
    obs_ = [obs; rand(rng, 50)]
    
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:lassoqr, window=100, quantiles=prob, retrain=0)

    quantiles = Matrix{Float64}(undef, 50, 2)
    for i in 1:50
        predict!(lassoqr, @view(quantiles[i, :]), pred_[100+i, :])
    end

    @test quantiles ≈ viewpred(qf) atol=1e-7
end

@testset "LassoQR regularization boundaries" begin
    @test_throws ArgumentError LassoQR(1, 1, 0.5)
    @test_throws ArgumentError LassoQR(8, 1, 0.5; nlambdas=0)
    @test_throws ArgumentError LassoQR(8, 1, 0.5; nlambdas=2, minlambda=0.0)
    for λ in (-0.1, Inf, NaN)
        @test_throws ArgumentError LassoQR(8, 1, 0.5; minlambda=λ)
    end

    x = collect(1.0:8.0)
    m = LassoQR(8, 1, 0.25:0.25:0.75; nlambdas=1, minlambda=0.0)
    train(m, x, x)
    @test predict(m, 10.0) ≈ fill(10.0, 3)

    m = LassoQR(8, 1, 0.5)
    train(m, ones(8), x)
    @test getlambdas(m) == [0.0]
    @test predict(m, 1.0) == predict(m, 10.0)
    train(m, x, fill(3.0, 8))
    @test getlambdas(m) == [0.0]
    @test predict(m, 10.0) == [3.0]
end
