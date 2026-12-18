@testset "Forecasts" begin
    rng = MersenneTwister(8)
    pred = sort(rand(rng, 100, 2), dims=2)
    obs = rand(rng, 100)
    id = collect(Int64, 5:5:500)
    pf = PointForecasts(pred, obs, id)
    qf = QuantForecasts(pred, obs, id)

    @test length(pf) == 100
    @test length(qf) == 100

    @test viewpred(qf) ≈ getpred(qf)
    @test viewobs(qf) ≈ getobs(qf)
    @test viewid(qf) == getid(qf)
    @test viewprob(qf) ≈ getprob(qf)

    I = 1:11:100
    @test viewpred(pf, I) ≈ @view(pred[I, :])
    @test viewobs(qf, I) ≈ @view(obs[I])
    @test viewid(pf, I) == @view(id[I])
    @test viewprob(qf, 1) ≈ [1/3]
          
    @test getpred(pf, 100) ≈ pf[end][:pred]
    @test getobs(qf, 100) ≈ qf[end][:obs]
    @test getid(pf, 1) == pf[begin][:id]
    @test getprob(qf) ≈ qf[begin][:prob]

    
    @test pf(5)[:obs] ≈ obs[begin]
    @test viewobs(qf(id[I])) ≈ @view(obs[I])
    @test viewobs(pf(id[1], id[10])) ≈ @view(obs[1:10])
    @test viewobs(pf[I]) ≈ @view(obs[I])

    pf_roundtrip = couple(decouple(pf))
    qf_roundtrip = couple(decouple(qf))
    @test checkmatch(pf_roundtrip, pf, checkpred=true)
    @test checkmatch(qf_roundtrip, qf, checkpred=true)
    @test getpred(pf_roundtrip) == pred
    @test getpred(qf_roundtrip) == pred
    
    @test sprint(show, pf) == "PointForecasts{Float64, Int64} with a pool of 2 forecast(s) at 100 timesteps, between 5 and 500\n"
    @test sprint(show, qf) == "QuantForecasts{Float64, Int64} with a pool of 2 forecast(s) at 100 timesteps, between 5 and 500\n"

    pred = Float32[1 2; 3 4]
    obs = [1.5, 3.5]
    id = Int32[10, 20]
    prob = Float16[0.25, 0.75]

    pf = PointForecasts(pred, obs, id)
    @test pf isa PointForecasts{Float64, Int32}
    @test getpred(pf) == pred
    @test getobs(pf) == obs
    @test getid(pf) == id

    qf = QuantForecasts(pred, obs, id, prob)
    @test qf isa QuantForecasts{Float64, Int32}
    @test getpred(qf) == pred
    @test getobs(qf) == obs
    @test getid(qf) == id
    @test getprob(qf) == prob

    qf = QuantForecasts(@view(pred[:, 1]), obs, id, Float32(0.25))
    @test qf isa QuantForecasts{Float64, Int32}
    @test vec(getpred(qf)) == pred[:, 1]
    @test getprob(qf) == [0.25]

    qf = QuantForecasts(pred, obs, id)
    @test qf isa QuantForecasts{Float64, Int32}
    @test getprob(qf) ≈ [1/3, 2/3]
end

@testset "Forecast prediction copies and views" begin
    pf = PointForecasts([1.0, 2.0], zeros(2))
    pred_copy = getpred(pf)
    pred_copy[1, 1] = 3.0
    @test getpred(pf, 1, 1) == 1.0

    pred_view = viewpred(pf)
    pred_view[1, 1] = 4.0
    @test getpred(pf, 1, 1) == 4.0
end

@testset "Mixed precision point forecasts" begin
    pred = Float32[1, 2]
    obs = [1.5, 2.5]
    @test PointForecasts(pred, obs) isa PointForecasts{Float64, Int}
    @test PointForecasts(reshape(pred, :, 1), obs) isa PointForecasts{Float64, Int}
    @test PointForecasts(obs, pred, Int32[5, 6]) isa PointForecasts{Float64, Int32}
end

@testset "Empty forecast display and collection matching" begin
    for f in (PointForecasts(zeros(0, 2), Float64[]), QuantForecasts(zeros(0, 2), Float64[]))
        @test sprint(show, f) == "$(typeof(f)) with a pool of 2 forecast(s) at 0 timesteps\n"
        @test checkmatch([f]) === true
        @test checkmatch([f, f]; checkpred=true) === true
    end
end

@testset "Model and forecast precision" begin
    for F in (Float16, Float32)
        pf = PointForecasts(F[1, 2, 3, 4, 5, 6], F[3, 1, 4, 2, 7, 5])
        for method in (:normal, :cp, :idr, :qr, :fhs)
            qf = point2quant(pf, method, 3, 3)
            @test eltype(viewpred(qf)) == F
            @test eltype(viewpred(conformalize(qf; window=2))) == F
        end
    end
end

@testset "Probability storage and rolling averages" begin
    levels = [0.50001, 0.5002]
    pf = PointForecasts(zeros(Float16, 3), Float16[-1, 1, 0])
    qf = point2quant(pf, :normal, 2, levels)
    @test getprob(qf) == levels
    @test eltype(viewprob(qf)) === Float64
    @test eltype(viewpred(qf)) === Float16
    @test getprob(paverage(qf)) == levels
    @test getprob(conformalize(QuantForecasts(zeros(Float16, 3, 2), getobs(pf), levels); window=2)) == levels

    pooled = PointForecasts(Float16[0 0; 2048 2050; 2048 2050; 2048 2048; 0 0], fill(Float16(2048), 5))
    result = point2quant(pooled, :normal, 2, 0.5; start=4, stop=4)
    @test getpred(result, 1, 1) === Float16(2047)
    @test getid(result) == [4]
end
