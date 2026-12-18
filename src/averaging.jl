_average_type(fs) = mapreduce(f -> eltype(f.pred), promote_type, fs)

"""
    average(pf; agg::Symbol=:mean)
Average the pool of point predictions from `pf`. Return `PointForecasts` containing averaged forecasts, keyword argument `agg` specifies whether to average using simple mean (`:mean`) or median (`:median`).

## Methods
- `average(pf::PointForecasts)` to average the pool of forecasts in `pf`
- `average(pfs::AbstractVector{<:PointForecasts})` to average all individual forecasts from every `PointForecasts` in `pfs`
- calling with multiple `PointForecasts` objects as consecutive arguments, e.g. `average(pf1, pf2, pf3)`, is equivalent to `average([pf1, pf2, pf3])`
"""
function average(pf::PointForecasts; agg::Symbol=:mean)
    npred(pf) == 1 && return pf
    if agg == :mean
        aggpred = vec(mean(viewpred(pf), dims=2))
    elseif agg == :median
        aggpred = vec(median(viewpred(pf), dims=2))
    else
        throw(ArgumentError("$(agg) is not a viable aggregation scheme"))
    end
    return PointForecasts(
        aggpred,
        getobs(pf),
        getid(pf))
end

function average(pfs::AbstractVector{<:PointForecasts}; agg::Symbol=:mean)
    checkmatch(pfs)
    m = sum(npred, pfs)
    m > 1 || return pfs[begin]
    (agg == :mean || agg == :median) || throw(ArgumentError("$(agg) is not a viable aggregation scheme"))
    F = _average_type(pfs)
    avepred = Vector{F}(undef, length(pfs[begin]))
    auxiliary = Vector{F}(undef, m)
    for t in eachindex(pfs[begin])
        i = 0
        for pf in pfs
            for j in 1:npred(pf)
                auxiliary[i+=1] = getpred(pf, t, j)
            end
        end
        avepred[t] = agg == :mean ? mean(auxiliary) : median(auxiliary)
    end
    return PointForecasts(
        avepred,
        getobs(pfs[begin]),
        getid(pfs[begin]))
end

function average(pfs::PointForecasts...; agg::Symbol=:mean)
    average(collect(pfs); agg)
end

"""
    paverage(qfs::AbstractVector{<:QuantForecasts}[; quantiles])
Combine the predictive distributions in `qfs` with equal weights.

At each forecast time, each input assigns its first quantile value a probability mass equal to its level. Each subsequent value receives the difference between consecutive levels. These masses are divided by the number of inputs and accumulated in ascending order of the pooled values.

For each requested level, return the first value where the cumulative probability reaches that level. Levels above the total accumulated probability receive the largest pooled value.

Return `QuantForecasts` containing predictions of specified `quantiles`:
- `quantiles::AbstractVector{<:AbstractFloat}`: vector of probabilities
- `quantiles::AbstractFloat`: a single probability value
- `quantiles::Integer`: number of equidistant probability values (e.g. 99 for percentiles).

The function `paverage` can also be called by passing `QuantForecasts` objects as consecutive arguments, e.g. `paverage(qf1, qf2, qf3)` is equivalent to `paverage([qf1, qf2, qf3])`.

If `quantiles` argument is not provided, the function will default to the quantiles of the first `QuantForecasts` in `qfs`.
"""
paverage(qfs::AbstractVector{<:QuantForecasts}; quantiles=getprob(first(qfs))) = paverage(qfs, quantiles)

function paverage(qfs::QuantForecasts...; quantiles=getprob(first(qfs)))
    paverage(collect(qfs); quantiles)
end

function paverage(qfs::AbstractVector{<:QuantForecasts}, quantiles::AbstractVector{<:AbstractFloat})
    checkmatch(qfs)
    issorted(quantiles) || throw(ArgumentError("`quantiles` vector has to be sorted"))
    (quantiles[begin] > 0.0 && quantiles[end] < 1.0) || throw(ArgumentError("elements of `quantiles` must belong to an open (0, 1) interval"))
    F = _average_type(qfs)
    prob = Vector{F}(quantiles)
    pred = Matrix{F}(undef, length(qfs[begin]), length(prob))
    y = Vector{F}(undef, sum(npred(qf) for qf in qfs))
    T = promote_type(F, Float64)
    Δcdf = Vector{T}(undef, length(y))
    for t in eachindex(qfs[begin])
        i = 1
        for qf in qfs
            for j in 1:npred(qf)
                y[i] = getpred(qf, t, j)
                Δcdf[i] = T(getprob(qf, j)) - (j > 1 ? T(getprob(qf, j-1)) : zero(T))
                i += 1
            end
        end
        Δcdf ./= length(qfs)
        i = 1
        cdf = zero(T)
        ỹ = F(-Inf)
        for j in sortperm(y)
            cdf += Δcdf[j]
            ỹ = y[j]
            while cdf >= prob[i] || cdf ≈ T(prob[i])
                pred[t, i] = ỹ
                i == lastindex(prob) && @goto loopend
                i += 1
            end
        end
        pred[t, i:end] .= ỹ
        @label loopend
    end
    return QuantForecasts(
        pred,
        getobs(qfs[begin]),
        getid(qfs[begin]),
        prob
    )
end

paverage(qfs::AbstractVector{<:QuantForecasts}, quantiles::AbstractFloat) = paverage(qfs, [quantiles])

paverage(qfs::AbstractVector{<:QuantForecasts}, quantiles::Integer) = paverage(qfs, equidistant(quantiles, _average_type(qfs)))

"""
    qaverage(qfs::AbstractVector{<:QuantForecasts})
Average probabilistic predictions from `qfs` by averaging the quantiles.

The function `qaverage` can also be called by passing `QuantForecasts` objects as consecutive arguments, e.g. `qaverage(qf1, qf2, qf3)` is equivalent to `qaverage([qf1, qf2, qf3])`.

Return `QuantForecasts` containing quantile predictions at the same quantile levels as `QuantForecasts` in `qfs`.
"""
function qaverage(qfs::AbstractVector{<:QuantForecasts})
    checkmatch(qfs; checkpred=true)
    pred = zeros(_average_type(qfs), length(qfs[begin]), npred(qfs[begin]))
    for t in eachindex(qfs[begin])
        for i in 1:npred(qfs[begin])
            for qf in qfs
                pred[t, i] += getpred(qf, t, i)
            end
        end
    end
    pred ./= length(qfs)
    return QuantForecasts(
        pred,
        getobs(qfs[begin]),
        getid(qfs[begin]),
        getprob(qfs[begin])
    )
end

function qaverage(qfs::QuantForecasts...)
    qaverage(collect(qfs))
end
