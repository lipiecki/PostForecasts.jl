@testset "Error handling" verbose=true begin
    @testset "Unknown arguments" begin
        pf = PointForecasts(zeros(100), zeros(100))
        @test_throws ArgumentError point2quant(pf, method=:unknown, window=10, quantiles=99)

        pf = PointForecasts(zeros(2, 2), zeros(2))
        @test_throws ArgumentError average(pf, agg=:unknown)
        @test_throws ArgumentError average([pf, pf], agg=:unknown)
        @test_throws ArgumentError loaddata(:unknown)
        @test_throws ArgumentError loadforecasts("filename")
    end

    @testset "Matching PointForecasts" begin
        pf = PointForecasts(zeros(2, 2), zeros(2))
        @test checkmatch(pf, PointForecasts(ones(2, 2), zeros(2)))

        different_ids = PointForecasts(zeros(2, 2), zeros(2), [-1, 2])
        different_obs = PointForecasts(zeros(2, 2), ones(2))
        different_pool = PointForecasts(zeros(2), zeros(2))
        different_length = PointForecasts(zeros(3, 2), zeros(3))

        @test checkmatch(pf, different_pool)
        @test_throws ArgumentError checkmatch(pf, different_ids)
        @test_throws ArgumentError checkmatch(pf, different_obs)
        @test_throws ArgumentError checkmatch(pf, different_pool; checkpred=true)
        @test_throws ArgumentError checkmatch(pf, different_length)
    end

    @testset "Matching QuantForecasts" begin
        qf = QuantForecasts(zeros(2, 2), zeros(2))
        @test checkmatch(qf, QuantForecasts(ones(2, 2), zeros(2), [1/3, 2/3]); checkpred=true)

        different_ids = QuantForecasts(zeros(2, 2), zeros(2), [0, 1])
        different_obs = QuantForecasts(zeros(2, 2), ones(2))
        different_count = QuantForecasts(zeros(2), zeros(2), 0.25)
        different_levels = QuantForecasts(zeros(2, 2), zeros(2), [0.1, 0.9])
        different_length = QuantForecasts(zeros(3, 2), zeros(3))

        @test checkmatch(qf, different_count)
        @test checkmatch(qf, different_levels)
        @test_throws ArgumentError checkmatch(qf, different_ids)
        @test_throws ArgumentError checkmatch(qf, different_obs)
        @test_throws ArgumentError checkmatch(qf, different_count; checkpred=true)
        @test_throws ArgumentError checkmatch(qf, different_levels; checkpred=true)
        @test_throws ArgumentError checkmatch(qf, different_length)
    end

    @testset "Creating PointForecasts" begin
        @test PointForecasts(zeros(2, 2), zeros(2)) isa PointForecasts
        @test_throws ArgumentError PointForecasts(zeros(2, 2), zeros(3))
        @test_throws ArgumentError PointForecasts(zeros(2, 2), zeros(2), [1, 2, 3])
        @test_throws ArgumentError PointForecasts(zeros(2, 2), zeros(2), [1, 1])
    end

    @testset "Creating QuantForecasts" begin
        @test QuantForecasts(zeros(2, 2), zeros(2), [0.25, 0.75]) isa QuantForecasts
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(3), [0.25, 0.75])
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(2), [1, 2, 3], [0.25, 0.75])
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(2), [0.1])
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(2), [0.9, 0.1])
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(2), [0.0, 1.0])
        @test_throws ArgumentError QuantForecasts(zeros(2, 2), zeros(2), [1, 1], [0.25, 0.75])
        @test_throws ArgumentError QuantForecasts([0.0 0.0; 0.0 -1.0], zeros(2), [0.25, 0.75])
    end
end

@testset "Minimum training window" begin
    pf = PointForecasts(zeros(3), [1., 2., 3.])
    qf = QuantForecasts(zeros(3), getobs(pf), 0.5)
    for n in (-1, 0, 1)
        @test_throws ArgumentError CP(n)
        @test_throws ArgumentError IDR(n, 1)
        @test_throws ArgumentError GARCH(n)
        for M in (QR, iQR, LassoQR, SQR, iSQR)
            @test_throws ArgumentError M(n, 1, 0.5)
        end
        @test_throws ArgumentError getmodel(Val(:normal), n)
        @test_throws ArgumentError getmodel(Val(:zeronormal), n)
        @test_throws ArgumentError point2quant(pf, :normal, n, 0.5)
        @test_throws ArgumentError conformalize(qf; window=n)
        @test_throws ArgumentError conformalize!(qf; window=n)
    end
    for m in (Normal(), Normal(zeromean=true))
        @test !matchwindow(m, 1)
        @test matchwindow(m, 2)
        @test_throws ArgumentError train(m, zeros(1), ones(1))
        @test_throws ArgumentError train(m, zeros(1, 1), ones(1))
        @test_throws ArgumentError train(m, zeros(1, 2), ones(2))
        train(m, zeros(2, 1), [1., 2.])
        @test isfinite(predict(m, 0.0, 0.5))
    end
    @test length(point2quant(pf, :cp, 2, 0.5)) == 1
    @test length(conformalize(qf; window=2)) == 1
    @test_throws ArgumentError conformalize(qf; window=3)
    @test_throws ArgumentError conformalize!(qf; window=3)
end

@testset "Forecast bounds follow series order" begin
    ids = [10, 20, 90, 40]
    pf = PointForecasts(zeros(4), ones(4), ids)
    qf = QuantForecasts(zeros(4), ones(4), ids, 0.5)
    @test_throws ArgumentError point2quant(pf, :cp, 2, 0.5; start=40, stop=90)
    @test_throws ArgumentError point2quant(pf, :cp, 2, 0.5; stop=20)
    for calibrate in (conformalize, conformalize!)
        @test_throws ArgumentError calibrate(qf; window=2, start=40, stop=90)
        @test_throws ArgumentError calibrate(qf; window=2, stop=20)
    end
    @test iszero(getpred(qf))
    for (stop, expected) in ((90, [90]), (40, [90, 40]))
        @test getid(point2quant(pf, :cp, 2, 0.5; start=90, stop)) == expected
        @test getid(conformalize(qf; window=2, start=90, stop)) == expected
    end
    conformalize!(qf; window=2, start=90, stop=90)
    @test vec(getpred(qf)) == [0., 0., 1., 0.]
end
