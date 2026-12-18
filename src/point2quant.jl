"""
    point2quant(pf; method, window, quantiles[, start, stop, retrain])
Compute probabilistic forecast based on `pf::PointForecasts` using `PostModel` specified by `method::Symbol`.

Return `QuantForecasts` containing forecasts of specified `quantiles`:
- `quantiles::AbstractVector{<:AbstractFloat}`: vector of probabilities
- `quantiles::AbstractFloat`: a single probability value
- `quantiles::Integer`: number of equidistant probability values (e.g. 99 for percentiles).

## Available options for `method`:
- `:cp` for conformal prediction
- `:hs` for historical simulation
- `:idr` for isotonic distributional regression
- `:qr` for quantile regression
- `:iqr` for isotonic quantile regression
- `:lassoqr` for lasso quantile regression
- `:sqr` for smoothed quantile regression
- `:isqr` for isotonic smoothed quantile regression
- `:normal` for normal distribution of errors
- `:zeronormal` for normal distribution of errors with fixed mean equal to 0
- `:garch` for GARCH with normally distributed errors
- `:fhs` for GARCH with filtered historical simulation
- `:sfhs` for GARCH with symmetric filtered historical simulation

## Other keyword arguments:
- `window::Integer`: the number of past observations used for training the model, with `2 <= window < length(pf)`
- `start::Integer = pf.id[begin + window]`: specify the `id`entifier in `pf` at which quantile forecasts will start (if not provided, the first available will be used)
- `stop::Integer = pf.id[end]`: specify the `id`entifier in `pf` at which quantile forecasts will stop (if not provided, the last available will be used)
- `retrain::Integer = 1` controls how often the model is recalibrated. The model is fitted before the first forecast and recalibrated every `retrain` steps. Set `retrain = 0` to fit it only once. For `retrain > 1`, each block of forecasts can be treated as a multi-horizon forecast from the latest calibration. Each horizon uses its corresponding point forecast, and observations that arrive between calibrations are used only when fitting a model at a later recalibration.

## Note
- The inclusive range from `start` to `stop` follows the order of the series. Both may identify the same observation.
- the function can also be called with `method`, `window` and `quantiles` as positional arguments
- `:qr`, `:iqr`, `:lassoqr`, `:sqr`, and `:isqr` support multiple regressors.
- `:idr` partially supports multiple regressors: one isotonic regression is fitted to each forecast and the final predictive distribution is an average of individual distributions
- `:cp`, `:hs`, `:normal`, `:zeronormal`, `:garch`, `:fhs`, and `:sfhs` use a single regressor. If `pf` contains multiple point forecasts, these methods postprocess their average.
"""
point2quant(pf::PointForecasts{F, I}; method, window, quantiles, kwargs...) where {F, I} = point2quant(pf, method, window, quantiles; kwargs...)

function point2quant(pf::PointForecasts{F, I}, method::Symbol, window::Integer, quantiles::AbstractVector{<:AbstractFloat}; start::Union{Nothing, Integer}=nothing, stop::Union{Nothing, Integer}=nothing, retrain::Integer=1) where {F, I}
    first, last = _forecast_bounds(pf, window, start, stop)
    retrain >= 0 || throw(ArgumentError("`retrain` must be non-negative"))
    model = getmodel(Val(method), window, npred(pf), quantiles)
    prob = model isa RegressionModel ? model.prob : _check_levels(_floatdata(quantiles))
    pred = Matrix{F}(undef, last-first+1, length(prob))
    rows = first-window:last
    X = viewpred(pf, rows)
    X = model isa UniPostModel && npred(pf) > 1 ? mean(Float64, X; dims=2) : _floatdata(X)
    Y = _floatdata(viewobs(pf, rows))
    for i in axes(pred, 1)
        if i == 1 || (retrain > 0 && (i - 1) % retrain == 0)
            history = i:i+window-1
            @views _train(model, X[history, :], Y[history])
        end
        input = @view X[i+window, :]
        _predict!(model, @view(pred[i, :]), input, prob)
        advance!(model, input)
    end
    return QuantForecasts(
        pred,
        viewobs(pf, first:last),
        viewid(pf, first:last),
        prob
    )
end

function point2quant(pf::PointForecasts{F, I}, method::Symbol, window::Integer, quantiles::AbstractFloat; kwargs...) where {F, I}
   point2quant(pf, method, window, [quantiles]; kwargs...)
end
    
function point2quant(pf::PointForecasts{F, I}, method::Symbol, window::Integer, quantiles::Integer; kwargs...) where {F, I}
    point2quant(pf, method, window, equidistant(quantiles); kwargs...)
end
