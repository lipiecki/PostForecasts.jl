"""
    getmodel([::Type{<:AbstractFloat}=Float64,] ::Val, params...)
Helper function that dispatches the model based on the model name passed as `Val`.

## Available methods
- `getmodel([type,] Val(:qr), n, m, prob)` for quantile regression
- `getmodel([type,] Val(:iqr), n, m, prob)` for isotonic quantile regression
- `getmodel([type,] Val(:lassoqr), n, m, prob)` for lasso quantile regression
- `getmodel([type,] Val(:sqr), n, m, prob)` for smoothed quantile regression
- `getmodel([type,] Val(:isqr), n, m, prob)` for isotonic smoothed quantile regression
- `getmodel([type,] Val(:cp), n)` for Conformal Prediction
- `getmodel([type,] Val(:hs), n)` for Conformal Prediction with non-symmetric errors (a.k.a. Historical Simulation)
- `getmodel([type,] Val(:idr), n, m)` for Isotonic Distributional Regression
- `getmodel([type,] Val(:normal))` for Normal distribution of errors
- `getmodel([type,] Val(:zeronormal))` for Normal distribution of errors with fixed mean equal to 0
- `getmodel([type,] Val(:garch), n)` for GARCH with normally distributed errors
- `getmodel([type,] Val(:fhs), n)` for GARCH with filtered historical simulation
- `getmodel([type,] Val(:sfhs), n)` for GARCH with symmetric filtered historical simulation

where `n` is the length of the training window (at least two observations), `m` is the number of regressors and `prob` is the probability (scalar value or vector).

Return an appropriate `PostModel`.
"""
getmodel(modelname::Val, params::Vararg) = getmodel(Float64, modelname, params...)
getmodel(::Type{<:AbstractFloat}, ::Val, ::Vararg) = throw(ArgumentError("provided model name not recognized"))

"""
    nreg(m::PostModel)
Return the number of regressors of model `m`.
"""
nreg(::UniPostModel) = 1

"""
    matchwindow(m::PostModel, window::Integer)
Return `true` if `window` matches the specification of model `m`, otherwise return `false`.
"""
matchwindow(::PostModel, window::Integer) = window >= 2

"""
    checkmatch(fs::AbstractVector{T}; checkpred::Bool=false) where T<:Union{PointForecasts, QuantForecasts}
Check if Forecasts in `fs` correspond to the same timeseries, i.e.:
- all their `id`entifiers match
- all their `obs`ervations match.

Additionally, provided that `checkpred=true`, check if:
- their number of forecasts match
- their `prob`abilities match.

The function `checkmatch` can also be called by passing `PointForecasts` or `QuantForecasts` objects as consecutive arguments, e.g. `checkmatch(f1, f2, f3)` is equivalent to `checkmatch([f1, f2, f3])`.

Return `true` or throw an `ArgumentError` if any of the requirements above is not met.
"""
function checkmatch(fs::AbstractVector{T}; checkpred::Bool=false) where T<:Union{PointForecasts, QuantForecasts}
    first, state = iterate(fs, firstindex(fs))
    nextstatepair = iterate(fs, state)
    while !isnothing(nextstatepair)
        next, state = nextstatepair
        length(first) == length(next) || throw(ArgumentError("Forecasts objects have different lengths"))
        if checkpred
            if T <: QuantForecasts
                (npred(first) == npred(next) && first.prob == next.prob) || throw(ArgumentError("Forecasts objects have different quantile levels"))
            else
                npred(first) == npred(next) || throw(ArgumentError("Forecasts objects have different sizes of forecast pools"))
            end
        end
        all(isapprox.(first.obs, next.obs; rtol=sqrt(eps(Float64)))) || throw(ArgumentError("Forecasts objects have incompatible `obs`ervations"))
        first.id == next.id || throw(ArgumentError("Forecasts objects have incompatible `id`entifiers"))
        nextstatepair = iterate(fs, state)
    end
    return true
end

function checkmatch(fs::Vararg{T, N}; checkpred::Bool=false) where {T<:Union{PointForecasts, QuantForecasts}, N}
    v = Vector{T}(undef, N)
    v .= fs
    return checkmatch(v; checkpred)
end

"""
    set_hyperparam(name::Symbol, value::Any)
Set the value of the hyperparameter `name` to `value`. The hyperparameters are stored in the package dictionary `HYPERPARAMS`.
"""
function set_hyperparam(name::Symbol, value::Any)
    haskey(HYPERPARAMS, name) || throw(ArgumentError("hyperparameter not found"))
    if isa(HYPERPARAMS[name], Ref)
        HYPERPARAMS[name][] = eltype(HYPERPARAMS[name])(value)
    else
        HYPERPARAMS[name] = convert(typeof(HYPERPARAMS[name]), copy(value))
    end
end

"""
    get_hyperparam(name::Symbol)
Get the value of the hyperparameter `name` from the package dictionary `HYPERPARAMS`.
"""
function get_hyperparam(name::Symbol)
    haskey(HYPERPARAMS, name) || throw(ArgumentError("hyperparameter not found"))
    if isa(HYPERPARAMS[name], Ref)
        return HYPERPARAMS[name][]
    else
        return copy(HYPERPARAMS[name])
    end
end

"""
    advance!(model::PostModel[, input])
Advance the state of `model` by one step, optionally passing `input`. The default method leaves the model state unchanged.

For `GARCH`, call `advance!(model)` between predictions at successive horizons. The update uses the current variance forecast in place of the unknown squared error. `point2quant` calls `advance!` after each prediction.
"""
advance!(::PostModel, ::Vararg{Union{Number, AbstractVector{<:Number}}})::Nothing = nothing
