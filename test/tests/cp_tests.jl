@testset "CP" begin
    rng = MersenneTwister(5)
    pred = rand(rng, 100)
    obs = rand(rng, 100)
    
    λ = sort(abs.(obs - pred))
    model = CP(100)
    train(model, pred, obs)
    
    @test λ ≈ getscores(model)

    pred_ = [pred; rand(rng, 50)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:cp, window=100, quantiles=99, retrain=0)
    corrections = [-quantile(λ, 0.98:-0.02:0.02, sorted=true, alpha=1, beta=1); 0.0; quantile(λ, 0.02:0.02:0.98, sorted=true, alpha=1, beta=1)]
    
    quantiles = Matrix{Float64}(undef, 50, 99)
    quantiles2 = similar(quantiles)
    quantiles3 = similar(quantiles)
    quantiles4 = similar(quantiles)
    refquantiles = similar(quantiles)
    medians = Vector{Float64}(undef, 50)
    medians2 = similar(medians)
    
    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], 0.01:0.01:0.99)
        predict!(model, @view(quantiles2[i, :]), [pred_[100+i]], 0.01:0.01:0.99)
        quantiles3[i, :] = predict(model, pred_[100+i], 0.01:0.01:0.99)
        quantiles4[i, :] = predict(model, [pred_[100+i]], 0.01:0.01:0.99)
        refquantiles[i, :] = pred_[100 + i] .+ corrections
        medians[i] = predict(model, pred_[100+i], 0.5)
        medians2[i] = predict(model, [pred_[100+i]], 0.5)
    end

    @test quantiles ≈ viewpred(qf)
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3
    @test quantiles ≈ quantiles4
    @test quantiles ≈ refquantiles
    @test @views(quantiles[:, 50]) ≈ medians
    @test medians ≈ medians2

    λ = sort((obs - pred))
    model = CP(100, abs=false)
    train(model, reshape(pred, 100, 1), obs)

    @test λ ≈ getscores(model)

    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:hs, window=100, quantiles=99, retrain=0)
    corrections = quantile(λ, 0.01:0.01:0.99, sorted=true, alpha=1, beta=1)

    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], 0.01:0.01:0.99)
        predict!(model, @view(quantiles2[i, :]), [pred_[100+i]], 0.01:0.01:0.99)
        quantiles3[i, :] = predict(model, pred_[100+i], 0.01:0.01:0.99)
        quantiles4[i, :] = predict(model, [pred_[100+i]], 0.01:0.01:0.99)
        refquantiles[i, :] = pred_[100 + i] .+ corrections
        medians[i] = predict(model, pred_[100+i], 0.5)
        medians2[i] = predict(model, [pred_[100+i]], 0.5)
    end

    @test quantiles ≈ viewpred(qf)
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3
    @test quantiles ≈ quantiles4
    @test quantiles ≈ refquantiles
    @test @views(quantiles[:, 50]) ≈ medians
    @test medians ≈ medians2
end

@testset "Empirical historical simulation widens interpolated intervals" begin
    settings = (:sample_quantile, :quantile_alpha, :quantile_beta)
    previous = get_hyperparam.(settings)
    scores = [-20.0, -10.0, -4.0, -2.0, 0.0, 2.0, 7.0, 13.0, 30.0, 50.0]
    n = length(scores)
    levels = [0.25, 0.375, 0.5, 0.625, 0.75]
    try
        set_hyperparam(:quantile_alpha, 1.0)
        set_hyperparam(:quantile_beta, 1.0)
        set_hyperparam(:sample_quantile, :interp)
        interpolated = CP(n; abs=false)
        train(interpolated, zeros(n), scores)
        reference = predict(interpolated, 0.0, levels)

        set_hyperparam(:sample_quantile, :emp)
        model = CP(n; abs=false)
        train(model, zeros(n), scores)
        prediction = predict(model, 0.0, levels)
        @test prediction == [-10.0, -2.0, 1.0, 7.0, 30.0]
        @test all(prediction[1:2] .< reference[1:2])
        @test all(prediction[4:5] .> reference[4:5])
        @test predict(model, 0.0, 0.5) == 1.0

        set_hyperparam(:quantile_alpha, 0.0)
        set_hyperparam(:quantile_beta, 0.0)
        forecasts = PointForecasts(zeros(n + 1), [scores; 0.0])
        @test vec(viewpred(point2quant(forecasts; method=:hs, window=n, quantiles=levels))) == prediction
    finally
        for (name, value) in zip(settings, previous)
            set_hyperparam(name, value)
        end
    end
end

@testset "Empirical signed scores preserve symmetry" begin
    previous = get_hyperparam(:sample_quantile)
    try
        set_hyperparam(:sample_quantile, :emp)
        signed = CP(518; abs=false)
        train(signed, zeros(518), collect(-258.5:258.5))
        absolute = CP(1024)
        train(absolute, zeros(1024), collect(1.:1024.))
        for F in (Float16, Float32, Float64)
            @test predict(signed, 0, F[0.125, 0.875]) == [-195.5, 195.5]
            @test predict(absolute, 0, F[0.25, 0.75]) == [-513, 513]
            model = CP(7; abs=false)
            train(model, zeros(F, 7), F.(-3:3))
            @test predict(model, 0, F[0.25, 0.5, 0.75]) == [-2, 0, 2]

            levels = (1:99) ./ 100
            for n in (2, 8, 49, 99, 100)
                model = CP(n; abs=false)
                train(model, zeros(F, n), F.(1:n) .- F((n + 1) / 2))
                corrections = predict(model, 10, levels) .- 10
                @test corrections == -reverse(corrections)
                @test issorted(corrections)
                if n == 49
                    @test predict(model, 0, 0.42) == -4
                    @test predict(model, 0, 0.58) == 4
                end
            end
        end
    finally
        set_hyperparam(:sample_quantile, previous)
    end
end

@testset "Empirical probability conversion" begin
    previous = get_hyperparam(:sample_quantile)
    try
        set_hyperparam(:sample_quantile, :emp)
        pf = PointForecasts(zeros(Float32, 10), Float32.(1:10))
        for (method, expected) in ((:cp, 7), (:hs, 9))
            model = CP(9; abs=method == :cp)
            train(model, zeros(9), collect(1:9))
            @test predict(model, 0, 0.8f0) == expected
            @test predict(model, 0, 0.8) == expected - 1
            for F in (Float16, Float32, Float64)
                levels = F[0.2, 0.5, 0.8]
                qf = point2quant(pf, method, 9, levels)
                stored = getprob(qf)
                @test stored == Float64.(levels)
                predictions = predict(model, 0, stored)
                @test getpred(qf, 1) == predictions
                @test predict(model, 0, levels) == predictions
                @test [predict(model, 0, p) for p in levels] == predictions
                output = similar(predictions)
                predict!(model, output, 0, levels)
                @test output == predictions
            end
        end
    finally
        set_hyperparam(:sample_quantile, previous)
    end
end

@testset "Empirical absolute-score ranks" begin
    previous = get_hyperparam(:sample_quantile)
    try
        set_hyperparam(:sample_quantile, :emp)
        model = CP(10)
        train(model, zeros(10), collect(1.0:10.0))
        @test predict(model, 0.0, [0.3125, 0.5, 0.6875]) == [-5.0, 0.0, 5.0]

        tied = CP(4)
        train(tied, zeros(4), [1.0, 2.0, 2.0, 4.0])
        @test predict(tied, 0.0, [0.225, 0.775]) == [-2.0, 2.0]

        small = CP(3)
        train(small, zeros(3), [1.0, 2.0, 4.0])
        @test predict(small, 0.0, [0.05, 0.95]) == [-4.0, 4.0]

        boundary = CP(4)
        train(boundary, zeros(4), collect(1.0:4.0))
        @test predict(boundary, 0.0, [0.25, 0.75]) == [-3.0, 3.0]
        @test predict(boundary, 0.0, [0.2, 0.8]) == [-3.0, 3.0]

        half = CP(100)
        train(half, zeros(Float16, 100), Float16.(1:100))
        @test predict(half, 0, Float16[0.125, 0.5, 0.875]) == [-76, 0, 76]

        for n in (4, 9, 49, 99, 100)
            pf = PointForecasts(zeros(Float16, n+1), Float16.(1:n+1))
            qf = point2quant(pf, :cp, n, 99)
            expected = [sign(i - 50) * min(n, cld(abs(2i - 100) * (n + 1), 100)) for i in 1:99]
            @test getpred(qf, 1) == expected

            for F in (Float32, Float64)
                model = CP(n)
                train(model, zeros(F, n), F.(1:n))
                @test predict(model, zero(F), (1:99) ./ 100) == expected
            end
        end
    finally
        set_hyperparam(:sample_quantile, previous)
    end
end

@testset "CP with Float32 inputs and custom interpolation parameters" begin
    settings = (:sample_quantile, :quantile_alpha, :quantile_beta)
    previous = get_hyperparam.(settings)
    try
        alpha, beta = 0.25, 0.75
        set_hyperparam(:sample_quantile, :interp)
        set_hyperparam(:quantile_alpha, alpha)
        set_hyperparam(:quantile_beta, beta)
        scores = Float32[-4, -2, 1, 8]
        prob = Float32[0.25, 0.5, 0.75]
        input = 10f0

        for absolute in (false, true)
            model = CP(length(scores); abs=absolute)
            train(model, zeros(Float32, length(scores)), scores)
            if absolute
                radius = quantile(abs.(scores), 0.5f0; alpha, beta)
                expected = [input - radius, input, input + radius]
            else
                expected = input .+ quantile(scores, prob; alpha, beta)
            end

            scalar = [predict(model, input, p) for p in prob]
            @test scalar isa Vector{Float64}
            @test scalar ≈ expected
            batch = predict(model, input, prob)
            @test batch isa Vector{Float64}
            @test batch ≈ expected
            output = similar(batch)
            predict!(model, output, input, prob)
            @test output ≈ expected
        end

        model = CP(2)
        train(model, zeros(Float32, 2), fill(Float32(Inf), 2))
        @test predict(model, input, 0.5f0) === Float64(input)
        @test predict(model, input, Float32[0.5, 0.5]) == [input, input]
    finally
        for (name, value) in zip(settings, previous)
            set_hyperparam(name, value)
        end
    end
end
