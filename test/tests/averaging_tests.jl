@testset "Forecast averaging" begin    
    rng = MersenneTwister(9)
    pred = rand(rng, 100, 3)
    sort!(pred, dims=2)
    obs = rand(rng, 100)
    pf = PointForecasts(pred, obs, Vector(1:100))
    
    pfm = average(pf)
    pfm2 = average(decouple(pf))
    @test viewpred(pfm) ≈ mean(pred, dims = 2)
    @test viewpred(pfm) ≈ viewpred(pfm2)
    @test viewpred(pfm2) ≈ viewpred(average(decouple(pf)...))

    pfm = average(pf, agg=:median)
    pfm2 = average(decouple(pf), agg=:median)
    @test viewpred(pfm) ≈ @view(pred[:, 2])
    @test viewpred(pfm) ≈ viewpred(pfm2)
    @test viewpred(pfm2) ≈ viewpred(average(decouple(pf)..., agg=:median))

    qf1 = QuantForecasts( [-ones(100) zeros(100) ones(100)], obs, [0.25, 0.5, 0.75])
    qf2 = QuantForecasts([-ones(100)./2 zeros(100) ones(100)./2], obs, [0.25, 0.5, 0.75])
    qfp = paverage([qf1, qf2], quantiles=[0.125, 0.25, 0.5, 0.625, 0.75])
    qfq = qaverage([qf1, qf2])
    qfpmedian = paverage([qf1, qf2], quantiles=0.5)
    qfpmedian2 = paverage([qf1, qf2], quantiles=1)
    
    quantiles = [-ones(100) -ones(100)./2 zeros(100) ones(100)./2 ones(100)]
    @test viewpred(qfp) ≈ quantiles
    @test viewpred(qfp, eachindex(qfp), 3) ≈ viewpred(qfpmedian)
    @test viewpred(qfpmedian) ≈ viewpred(qfpmedian2)
    @test viewpred(qfq) ≈ [-ones(100).*0.75 zeros(100) ones(100).*0.75]
    @test viewpred(qfq) ≈ viewpred(qaverage(qf1, qf2))
    @test viewpred(qfpmedian) ≈ viewpred(paverage(qf1, qf2, quantiles=0.5))
    @test viewpred(paverage(qf1, qf2, quantiles=0.8)) ≈ viewpred(paverage(qf1, qf2, quantiles=0.75))
end

@testset "Averaging precision" begin
    id = Int32[10, 20]
    for A in (Float32, Float64), B in (Float32, Float64)
        F = promote_type(A, B)
        a = PointForecasts(A[1 3; 2 4], A[0, 1], id)
        b = PointForecasts(B[8, 9], B[0, 1], id)
        for (agg, expected) in ((:mean, [4, 5]), (:median, [3, 4]))
            for pf in (average([a, b]; agg), average(a, b; agg))
                @test pf isa PointForecasts{F, Int32}
                @test vec(getpred(pf)) == expected
                @test getobs(pf) == [0, 1]
                @test getid(pf) == id
            end
        end

        qa = QuantForecasts(A[1 5; 2 6], A[0, 1], id, A[0.25, 0.75])
        qb = QuantForecasts(B[3 7; 4 8], B[0, 1], id, B[0.25, 0.75])
        for qf in (qaverage([qa, qb]), qaverage(qa, qb))
            @test qf isa QuantForecasts{F, Int32}
            @test getpred(qf) == [2 6; 3 7]
        end
        for qf in (paverage([qa, qb]), paverage(qa, qb))
            @test qf isa QuantForecasts{F, Int32}
            @test getpred(qf) == [3 7; 4 8]
            @test getprob(qf) == [0.25, 0.75]
        end
        for levels in (1, 0.5, [0.5])
            qf = paverage(qa, qb; quantiles=levels)
            @test qf isa QuantForecasts{F, Int32}
            @test vec(getpred(qf)) == [5, 6]
        end
    end
end

@testset "Low precision arithmetic" begin
    pf = PointForecasts(Float16[40000 40000], Float16[0])
    qf = QuantForecasts(Float16[40000], Float16[-40000], Float16(0.5))
    @test getpred(average(pf), 1, 1) === Float16(40000)
    @test getpred(qaverage(qf, qf), 1, 1) === Float16(40000)
    @test mse(pf) == [1.6e9, 1.6e9]
    @test pinball(qf) == [40000.0]
end

@testset "Incompatible low precision forecasts" begin
    a = QuantForecasts(Float16[1], Float16[100], Float16(0.5))
    b = QuantForecasts(Float16[2], Float16[100], Float16(0.51))
    c = QuantForecasts(Float16[2], Float16[101], Float16(0.5))
    @test_throws ArgumentError qaverage(a, b)
    @test_throws ArgumentError qaverage(b, a)
    @test_throws ArgumentError qaverage(a, c)
end
