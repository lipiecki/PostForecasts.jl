@testset "Conformalization" begin
    rng = MersenneTwister(10)
    pred = sort(rand(rng, 150, 99), dims=2)
    obs = rand(rng, 150)
    qf = QuantForecasts(pred, obs)
    qfc = conformalize(qf, window=100)
    conformalize!(qf, window=100)
    qf = qf[101:end]
    
    @test all(viewpred(qfc) .≈ viewpred(qf))
    @test all(viewobs(qfc) .≈ viewobs(qf))
    @test all(viewid(qfc) .≈ viewid(qf))
    
    refquantiles = Matrix{Float64}(undef, 50, 99)
    for i in 1:50
        for j in 1:99
             refquantiles[i, j] = pred[100+i, j] + quantile(obs[i:100+i-1] - pred[i:100+i-1, j], j/100, alpha=1, beta=1)
        end
    end    
    
    sort!(refquantiles, dims=2)
    @test viewpred(qf) ≈ refquantiles
end

@testset "Bounded conformalization" begin
    pred = [0.0 10.0; 1.0 11.0; 2.0 12.0; 3.0 13.0; 4.0 14.0; 5.0 15.0]
    obs = [2.0, 6.0, 6.0, 12.0, 16.0, 20.0]
    ids = [10, 21, 35, 54, 78, 100]
    prob = [0.2, 0.7]
    qf = QuantForecasts(pred, obs, ids, prob)
    expected = [4.6 6.1; 7.2 7.7; 9.0 11.5]

    calibrated = conformalize(qf; window=2, start=35, stop=78)
    @test getpred(calibrated) ≈ expected
    @test getobs(calibrated) == obs[3:5]
    @test getid(calibrated) == ids[3:5]
    @test getprob(calibrated) == prob
    @test getpred(qf) == pred

    conformalize!(qf; window=2, start=35, stop=78)
    @test getpred(qf, 3:5) ≈ expected
    @test getpred(qf, [1, 2, 6]) == pred[[1, 2, 6], :]
    @test getobs(qf) == obs
    @test getid(qf) == ids
    @test getprob(qf) == prob
end
