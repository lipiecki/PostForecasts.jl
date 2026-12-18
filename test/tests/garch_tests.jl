@testset "GARCH" begin
    rng = MersenneTwister(3)
    n = 20_000
    residuals = randn(rng, n)
    alpha, beta, omega = 0.55, 0.3, 0.3
    variance = omega/(1 - alpha - beta)
    for i in eachindex(residuals)
        residuals[i] *= sqrt(variance)
        variance = alpha*variance + beta*residuals[i]^2 + omega
    end
    residuals[end] = 8.0

    model = GARCH(n)
    train(model, zeros(n), residuals)
    fitted_alpha, fitted_beta, fitted_omega = getparams(model)
    @test fitted_alpha ≈ alpha atol=0.1
    @test fitted_beta ≈ beta atol=0.1
    @test fitted_omega ≈ omega atol=0.1

    variance = mean(abs2, residuals)
    scores = similar(residuals)
    for i in eachindex(residuals)
        scores[i] = residuals[i]/sqrt(variance)
        variance = fitted_alpha*variance + fitted_beta*residuals[i]^2 + fitted_omega
    end

    prob = [0.25, 0.5, 0.75]
    normal_quantiles = [-0.6744897501960817, 0.0, 0.6744897501960817]
    @test predict(model, 0.0, prob) ≈ sqrt(variance)*normal_quantiles

    next_variance = (fitted_alpha + fitted_beta)*variance + fitted_omega
    @test abs(next_variance - variance) > 1.0
    advance!(model)
    @test predict(model, 0.0, prob) ≈ sqrt(next_variance)*normal_quantiles

    signed_quantiles = quantile(scores, prob, alpha=1, beta=1)
    absolute_median = quantile(abs.(scores), 0.5, alpha=1, beta=1)
    symmetric_quantiles = [-absolute_median, 0.0, absolute_median]
    pred = [zeros(n); 2.0; 3.0; 4.0]
    obs = [residuals; 100.0; -100.0; 0.0]
    pf = PointForecasts(pred, obs)
    third_variance = (fitted_alpha + fitted_beta)*next_variance + fitted_omega

    for (method, quantiles) in ((:garch, normal_quantiles), (:fhs, signed_quantiles), (:sfhs, symmetric_quantiles))
        qf = point2quant(pf, method=method, window=n, quantiles=prob, retrain=0)
        @test getid(qf) == n+1:n+3
        @test getprob(qf) == prob
        expected = pred[n+1:end] .+ sqrt.([variance, next_variance, third_variance]).*quantiles'
        @test getpred(qf) ≈ expected atol=1e-6
    end
end

@testset "GARCH zero-mean scaling" begin
    model = GARCH(8)
    train(model, zeros(8), fill(-3.0, 8))
    @test model.scale[] == 3.0
    @test model.errors == fill(-1.0, 8)

    train(model, ones(8), ones(8))
    @test predict(model, 2.0, [0.1, 0.5, 0.9]) == fill(2.0, 3)
end

@testset "GARCH optimization failure" begin
    x = zeros(10)
    y = [2., 4., 1., 5., 8., 3., 6., 7., 12., 9.]
    model = GARCH(10; filter=true, maxeval=1)
    @test_logs (:warn, r"GARCH.*MAXEVAL_REACHED") train(model, x, y)
    @test model.scale[] ≈ sqrt(mean(abs2, y))
    @test all(isfinite, predict(model, 1.0, [0.25, 0.75]))
    @test_throws ArgumentError train(model, x, fill(NaN, 10))
end

@testset "NLopt parameter selection" begin
    for model in (:GARCH, :SQR)
        params = [0.8, 0.1]
        candidate = [0.7, 0.2]
        @test_logs (:warn, r"using returned parameters") PostForecasts._apply_nlopt_result!(
            params, candidate, :FAILURE, NaN, model)
        @test params == candidate
        @test_logs (:warn, r"keeping initial parameters") PostForecasts._apply_nlopt_result!(
            params, [NaN, 0.4], :SUCCESS, 1.0, model)
        @test params == candidate
    end
end

@testset "Filtered GARCH sample quantiles" begin
    settings = (:sample_quantile, :quantile_alpha, :quantile_beta)
    previous = get_hyperparam.(settings)
    try
        set_hyperparam(:quantile_alpha, 0.0)
        set_hyperparam(:quantile_beta, 0.0)
        errors = [-2., 4., -1., 5., -8., 3., 6., -7., 12., 9.]
        prob = [0.1, 0.27, 0.5, 0.73, 0.9]
        for method in (:interp, :emp), absolute in (false, true)
            set_hyperparam(:sample_quantile, method)
            model = GARCH(length(errors); filter=true, abs=absolute)
            cp = CP(length(errors); abs=absolute)
            train(model, zeros(length(errors)), errors)
            train(cp, zeros(length(errors)), model.scores)
            set_hyperparam(:sample_quantile, method == :emp ? :interp : :emp)
            expected = 2 .+ model.σ[] * model.scale[] .* predict(cp, 0.0, prob)
            @test predict(model, 2.0, prob) ≈ expected
            @test predict(model, 2.0, prob[2]) ≈ expected[2]
            levels = Float32[2/11, 6/11, 8/11]
            @test predict(model, 2.0, levels) == predict(model, 2.0, Float64.(levels))
        end
    finally
        for (name, value) in zip(settings, previous)
            set_hyperparam(name, value)
        end
    end
end
