"""
    CP([type::Type{F}=Float64,] n::Integer[; abs::Bool=true]) where {F<:AbstractFloat}
Creates a `CP{F,Q}<:UniPostModel{F}<:PostModel{F}` model for conformal prediction that stores the non-conformity scores of `n` observations. Optional keyword argument `abs` specifies whether to use absolute errors.
"""
struct CP{F<:AbstractFloat, Q} <: UniPostModel{F}
    scores::Vector{F}
    abs::Bool
    sample_quantile::Q

    function CP(::Type{F}, n::Integer; abs::Bool=true) where {F<:AbstractFloat}
        _check_window(n)
        estimator = _sample_quantile_generator(abs)
        return new{F, typeof(estimator)}(Vector{F}(undef, n), abs, estimator)
    end
end

CP(n::Integer; abs::Bool=true) = CP(Float64, n; abs=abs)

getmodel(::Type{F}, ::Val{:cp}, params::Vararg) where {F<:AbstractFloat} = CP(F, params[1])

getmodel(::Type{F}, ::Val{:hs}, params::Vararg) where{F<:AbstractFloat} = CP(F, params[1], abs=false)

matchwindow(m::CP, window::Integer) = length(m.scores) == window

"""
    getscores(m::CP)
Return a vector of non-conformity score values from model `m`.
"""
function getscores(m::CP)
    return copy(m.scores)
end

function _train(m::CP, X::AbstractVecOrMat{<:Number}, Y::AbstractVector{<:Number})::Nothing
    map!(-, m.scores, Y, vec(X))
    m.abs && map!(abs, m.scores, m.scores)
    sort!(m.scores)
    return nothing
end

function _cp_prediction(m::CP, input, prob, q)
    m.abs && prob ≈ 0.5 && return convert(promote_type(typeof(input), typeof(q)), input)
    return input + q
end

function _predict(m::CP, input::Number, prob::AbstractFloat)
    return _cp_prediction(m, input, prob, m.sample_quantile(m.scores, prob))
end

function _predict(m::CP{F}, input::Number, prob::AbstractVector{<:AbstractFloat}) where {F<:AbstractFloat}
    output = Vector{F}(undef, length(prob))
    _predict!(m, output, input, prob)
    return output
end

function _predict!(m::CP, output::AbstractVector{<:AbstractFloat}, input::Number, prob::AbstractVector{<:AbstractFloat})::Nothing
    if applicable(m.sample_quantile, m.scores, prob)
        corrections = m.sample_quantile(m.scores, prob)
        map!(output, prob, corrections) do p, q
            _cp_prediction(m, input, p, q)
        end
    else
        map!(p -> _predict(m, input, p), output, prob)
    end
    return nothing
end

function _predict!(m::CP, output::AbstractVector{<:AbstractFloat}, input::AbstractVector{<:Number}, prob::AbstractVector{<:AbstractFloat})::Nothing
    isempty(output) && return nothing
    return _predict!(m, output, input[begin], prob)
end
