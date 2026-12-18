const RegressionModel = Union{QR, LassoQR, SQR}

function _model_input(m::PostModel, input::Union{Real, AbstractVector{<:Real}})
    Base.require_one_based_indexing(input)
    length(input) == nreg(m) || throw(ArgumentError("model requires $(nreg(m)) regressors"))
    m isa UniPostModel && return Float64(first(input))
    return input isa Real ? [Float64(input)] : _floatdata(input)
end

"""
    predict(m, input[, quantiles])
Predict quantiles of the predictive distribution from model `m::PostModel` as a Float64 scalar or vector conditional on `input`.

## Argument types 
- `input` can be of type `Real` or `AbstractVector{<:Real}`
- `quantiles` can be of type `AbstractFloat` (to return a single prediction) or `AbstractVector{<:AbstractFloat}` (to return a vector of predictions)

## Note
For `QR`, `LassoQR`, and `SQR`, omit `quantiles` to use all fitted levels. If you supply `quantiles`, each level must match a fitted level. The returned vector of predictions is sorted to avoid quantile crossing.
"""
function predict(m::PostModel, input::Union{Real, AbstractVector{<:Real}}, quantiles::AbstractFloat)::Float64
    p = Float64(quantiles)
    0 < p < 1 || throw(ArgumentError("quantile level must be in (0, 1)"))
    return _predict(m, _model_input(m, input), m isa RegressionModel ? quantiles : p)
end

function predict(m::PostModel, input::Union{Real, AbstractVector{<:Real}}, quantiles::AbstractVector{<:AbstractFloat})
    output = Vector{Float64}(undef, length(quantiles))
    predict!(m, output, input, quantiles)
    return output
end

function predict(m::RegressionModel, input::Union{Real, AbstractVector{<:Real}})
    output = Vector{Float64}(undef, length(m.prob))
    predict!(m, output, input)
    return output
end

"""
    predict!(m, output, input[, quantiles])
In-place version of `predict` that stores the results in the `output::AbstractVector{<:AbstractFloat}` vector.

## Argument types 
- `input` can be of type `Real` or `AbstractVector{<:Real}`
- `quantiles` needs to be of type `AbstractVector{<:AbstractFloat}`

## Note
For `QR`, `LassoQR`, and `SQR`, omit `quantiles` to use all fitted levels or specify a subset of fitted levels. The length of `output` must match the number of requested levels. Predictions are sorted to avoid quantile crossing.
"""
function predict!(m::PostModel, output::AbstractVector{<:AbstractFloat}, input::Union{Real, AbstractVector{<:Real}}, quantiles::AbstractVector{<:AbstractFloat})::Nothing
    Base.require_one_based_indexing(output, quantiles)
    length(output) == length(quantiles) || throw(ArgumentError("output length must match the number of quantiles"))
    prob = m isa RegressionModel ? quantiles : _floatdata(quantiles)
    _predict!(m, output, _model_input(m, input), _check_levels(prob))
end

predict!(m::RegressionModel, output::AbstractVector{<:AbstractFloat}, input::Union{Real, AbstractVector{<:Real}}) =
    predict!(m, output, input, m.prob)

function _predict!(m::UniPostModel, output, input::AbstractVector, prob)
    _predict!(m, output, first(input), prob)
end

function _predict!(m::UniPostModel, output, input::Real, prob)
    for i in eachindex(output)
        output[i] = _predict(m, input, prob[i])
    end
    return nothing
end

function _level_index(m, prob)
    levels = m.prob
    p = Float64(prob)
    i = searchsortedfirst(levels, p)
    if i > length(levels) || (i > 1 && p - levels[i-1] < levels[i] - p)
        i -= 1
    end
    fitted = levels[i]
    fitted ≈ p || typeof(prob)(fitted) == prob ||
        (m.probtype === Float32 && Float32(p) == fitted) ||
        (m.probtype === Float16 && Float16(p) == fitted) ||
        throw(ArgumentError("no fitted quantile matches $prob"))
    return i
end

_regressors(::QR, x) = x
_regressors(m::Union{LassoQR, SQR}, x) = @views (x .- m.zmean[1:end-1]) ./ m.zstd[1:end-1]
_response(::QR, y) = y
_response(m::Union{LassoQR, SQR}, y) = y*m.zstd[end] + m.zmean[end]

function _regression_prediction(m, x, j)
    return _response(m, m.W[end, j] + dot(@view(m.W[1:end-1, j]), x))
end

function _predict(m::RegressionModel, input, prob::AbstractFloat)
    return _regression_prediction(m, _regressors(m, input), _level_index(m, prob))
end

function _predict!(m::RegressionModel, output, input, prob)
    x = _regressors(m, input)
    for i in eachindex(output)
        j = prob === m.prob ? i : _level_index(m, prob[i])
        output[i] = _regression_prediction(m, x, j)
    end
    sort!(output)
    return nothing
end
