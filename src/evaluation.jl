"""
    mae(pf::PointForecasts)
Calculate Mean Absolute Error of predictions from `pf`. Return the vector of MAE corresponding to each forecaster.
"""
function mae(pf::PointForecasts)
    loss = zeros(npred(pf))
    for i in 1:npred(pf)
        for t in eachindex(pf)
            y = Float64(getobs(pf, t))
            x = Float64(getpred(pf, t, i))
            loss[i] += abs(y - x)
        end
    end
    loss /= length(pf)
    return loss
end

"""
    mape(pf::PointForecasts; eps=1e-9)
Calculate Mean Absolute Percentage Error of predictions from `pf`. Return the vector of MAPE corresponding to each forecaster.
"""
function mape(pf::PointForecasts; eps::AbstractFloat=1e-9)
    loss = zeros(npred(pf))
    for i in 1:npred(pf)
        for t in eachindex(pf)
            y = Float64(getobs(pf, t))
            x = Float64(getpred(pf, t, i))
            loss[i] += abs(y - x)/max(abs(y), eps)
        end
    end
    loss *= 100.0/length(pf)
    return loss
end

"""
    smape(pf::PointForecasts; eps=1e-9)
Calculate Symmetric Mean Absolute Percentage Error of predictions from `pf`. Return the vector of SMAPE corresponding to each forecaster.
"""
function smape(pf::PointForecasts; eps::AbstractFloat=1e-9)
    loss = zeros(npred(pf))
    for i in 1:npred(pf)
        for t in eachindex(pf)
            y = Float64(getobs(pf, t))
            x = Float64(getpred(pf, t, i))
            loss[i] += 2abs(y - x)/(max(abs(y), eps) + max(abs(x), eps))
        end
    end
    loss *= 100.0/length(pf)
    return loss
end


"""
    mse(pf::PointForecasts)
Calculate Mean Squared Error of predictions from `pf`. Return the vector of MSE corresponding to each forecaster.
"""
function mse(pf::PointForecasts)
    loss = zeros(npred(pf))
    for i in 1:npred(pf)
        for t in eachindex(pf)
            y = Float64(getobs(pf, t))
            x = Float64(getpred(pf, t, i))
            loss[i] += (y - x)^2
        end
    end
    loss /= length(pf)
    return loss
end

"""
    pinball(qf::QuantForecasts)
Calculate Pinball Loss over all quantiles in `qf`. Return the vector of Pinball Loss values corresponding to each quantile.
See [Gneiting 2011](https://doi.org/10.1016/j.ijforecast.2009.12.015) for more details about Pinball Loss. 

## Note
Twice the mean pinball loss over a dense grid of equally spaced quantile levels approximates the continuous ranked probability score (CRPS).
"""
function pinball(qf::QuantForecasts)
    loss = zeros(npred(qf))
    for i in 1:npred(qf)
        p = getprob(qf, i)
        for t in eachindex(qf)
            error = Float64(getobs(qf, t)) - Float64(getpred(qf, t, i))
            loss[i] += error < 0 ? -error*(1 - p) : error*p
        end
    end
    loss /= length(qf)
    return loss
end

"""
    crps(qf::QuantForecasts)
Approximate Continuous Ranked Probability Score using the Pinball Loss of quantile forecasts in `qf`, with `2mean(pinball(qf))`.

## Note
For an accurate approximation, use a dense grid of quantile levels `i / (n + 1)` for `i in 1:n`.
"""
function crps(qf::QuantForecasts)
    all(equidistant(npred(qf)) .≈ viewprob(qf)) || @warn "improper CRPS approximation: quantile grid of `qf` is not uniform"
    return 2mean(pinball(qf))
end

"""
    coverage(qf::QuantForecasts)
Calculate empirical coverage of quantile predictions in `qf`. Return the vector of coverage corresponding to each quantile. 
"""
function coverage(qf::QuantForecasts)
    cover = zeros(UInt, npred(qf))
    for i in 1:npred(qf)
        for t in eachindex(qf)
            if getobs(qf, t) <= getpred(qf, t, i)
                cover[i] += 1
            end
        end
    end
    return cover/length(qf)
end
