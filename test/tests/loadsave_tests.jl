@testset "Loading and saving" begin
    for hour in 1:24
        series = loaddata(Symbol("epex$hour"))
        @test length(series) == 1831
        @test getid(series, 1) == 20181227
        @test getid(series, length(series)) == 20231231
    end

    pf = loaddata("epex1")
    @test getobs(pf, 1) == 47.41
    pf2 = loaddlm(joinpath(@__DIR__, "..", "..", "data", "epex", "epex_hour1.csv"), idcol=1, obscol=2)
    
    @test viewpred(pf) ≈ viewpred(pf2)
    @test viewobs(pf) ≈ viewobs(pf2)
    @test viewid(pf) == viewid(pf2)

    pf = loaddata("pangu0u10")
    pf2 = loaddlm(joinpath(@__DIR__, "..", "..", "data", "pangu", "pangu_lead0.csv"), idcol=1, predcol = 2, obscol = 7, colnames=true)
    
    @test viewpred(pf) ≈ viewpred(pf2)
    @test viewobs(pf) ≈ viewobs(pf2)
    @test viewid(pf) == viewid(pf2)
    
    mktempdir() do dir
        filepath = joinpath(dir, "test")
        saveforecasts(pf, filepath)
        pf2 = loadforecasts(filepath*".pointf")

        @test viewpred(pf) == viewpred(pf2)
        @test viewobs(pf) == viewobs(pf2)
        @test viewid(pf) == viewid(pf2)

        pf2 = loadpointf(filepath)

        @test viewpred(pf) == viewpred(pf2)
        @test viewobs(pf) == viewobs(pf2)
        @test viewid(pf) == viewid(pf2)

        pred = Float32[1.1 2.2; 3.3 4.4]
        obs = Float32[1.5, 3.5]
        id = Int32[10, 30]
        prob = Float32[0.2, 0.7]
        qf = QuantForecasts(pred, obs, id, prob)
        saveforecasts(qf, filepath)
        qf2 = loadforecasts(filepath*".quantf")

        @test qf2 isa QuantForecasts{Float32, Int32}
        @test viewpred(qf2) == pred
        @test viewobs(qf2) == obs
        @test viewid(qf2) == id
        @test eltype(viewprob(qf2)) === Float64
        @test viewprob(qf2) == prob

        qf2 = loadquantf(filepath)

        @test qf2 isa QuantForecasts{Float32, Int32}
        @test viewpred(qf2) == pred
        @test viewobs(qf2) == obs
        @test viewid(qf2) == id
        @test eltype(viewprob(qf2)) === Float64
        @test viewprob(qf2) == prob
    end
end
