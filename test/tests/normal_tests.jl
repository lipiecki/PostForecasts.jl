@testset "Normal" begin
    rng = MersenneTwister(6)
    pred = rand(rng, 100)
    obs = pred + randn(rng, 100)

    model = Normal()
    train(model, pred, obs)

    @test all(getmean(model) ≈ sum(obs - pred)/100)
    @test all(getstd(model) ≈ sqrt(sum((obs - pred .- getmean(model)).^2)/(99)))

    pred_ = [pred; rand(rng, 50)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:normal, window=100, quantiles=99, retrain=0)

    quantiles = Matrix{Float64}(undef, 50, 99)
    quantiles2 = similar(quantiles)
    quantiles3 = similar(quantiles)
    quantiles4 = similar(quantiles)
    medians = Vector{Float64}(undef, 50)
    medians2 = similar(medians)

    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], 0.01:0.01:0.99)
        predict!(model, @view(quantiles2[i, :]), [pred_[100+i]], 0.01:0.01:0.99)
        quantiles3[i, :] = predict(model, pred_[100+i], 0.01:0.01:0.99)
        quantiles4[i, :] = predict(model, [pred_[100+i]], 0.01:0.01:0.99)
        medians[i] = predict(model, pred_[100+i], 0.5)
        medians2[i] = predict(model, [pred_[100+i]], 0.5)
    end

    @test quantiles ≈ viewpred(qf)
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3
    @test quantiles ≈ quantiles4
    @test @views(quantiles[:, 50]) ≈ medians
    @test medians ≈ medians2

    model = Normal(zeromean=true)
    train(model, reshape(pred, 100, 1), obs)

    @test all(getmean(model) ≈ 0.0)
    @test all(getstd(model) ≈ sqrt(sum((obs - pred).^2)/100))

    pred_ = [pred; rand(rng, 50)]
    obs_ = [obs; rand(rng, 50)]
    pf = PointForecasts(pred_, obs_)
    qf = point2quant(pf, method=:zeronormal, window=100, quantiles=99, retrain=0)

    for i in 1:50
        predict!(model, @view(quantiles[i, :]), pred_[100+i], 0.01:0.01:0.99)
        predict!(model, @view(quantiles2[i, :]), [pred_[100+i]], 0.01:0.01:0.99)
        quantiles3[i, :] = predict(model, pred_[100+i], 0.01:0.01:0.99)
        quantiles4[i, :] = predict(model, [pred_[100+i]], 0.01:0.01:0.99)
        medians[i] = predict(model, pred_[100+i], 0.5)
        medians2[i] = predict(model, [pred_[100+i]], 0.5)
    end

    @test quantiles ≈ viewpred(qf)
    @test quantiles ≈ quantiles2
    @test quantiles ≈ quantiles3
    @test quantiles ≈ quantiles4
    @test @views(quantiles[:, 50]) ≈ medians
    @test medians ≈ medians2
end

@testset "Rolling point2quant" begin
    pred = collect(1.0:9.0)
    obs = pred + [1, 3, 7, 9, 15, 21, 35, 45, 70]
    id = 10:10:90
    pf = PointForecasts(pred, obs, id)

    qf = point2quant(pf, method=:normal, window=2, quantiles=0.5, start=40, stop=80)
    @test getid(qf) == id[4:8]
    @test getobs(qf) == obs[4:8]
    @test vec(getpred(qf)) ≈ pred[4:8] + [5, 8, 12, 18, 28]

    qf = point2quant(pf, method=:normal, window=2, quantiles=0.5, start=40, stop=80, retrain=2)
    @test getid(qf) == id[4:8]
    @test vec(getpred(qf)) ≈ pred[4:8] + [5, 5, 12, 12, 28]
end

@testset "Normal tail quantiles" begin
    residuals = [2.0, 4.0, 6.0]
    prob = [0.25, 0.75]
    z = [-0.6744897501960817, 0.6744897501960817] # 25th and 75th percentiles of standard normal distribution

    model = Normal()
    train(model, zeros(3), residuals)
    @test predict(model, 10.0, prob) ≈ 14.0 .+ 2.0 .* z

    model = Normal(zeromean=true)
    train(model, zeros(3), residuals)
    @test predict(model, 10.0, prob) ≈ 10.0 .+ sqrt(56/3) .* z
end
