"""
    CP(n::Integer[; abs::Bool=true])
Creates a `CP{Q}<:UniPostModel<:PostModel` model for conformal prediction that stores the non-conformity scores of `n` observations. Optional keyword argument `abs` specifies whether to use absolute errors.
"""
struct CP{Q} <: UniPostModel
    scores::Vector{Float64}
    abs::Bool
    sample_quantile::Q

    function CP(n::Integer; abs::Bool=true)
        _check_window(n)
        estimator = _sample_quantile_generator(abs)
        return new{typeof(estimator)}(Vector{Float64}(undef, n), abs, estimator)
    end
end

getmodel(::Val{:cp}, n, args...) = CP(n)

getmodel(::Val{:hs}, n, args...) = CP(n, abs=false)

matchwindow(m::CP, window::Integer) = length(m.scores) == window

"""
    getscores(m::CP)
Return a vector of non-conformity score values from model `m`.
"""
function getscores(m::CP)
    return copy(m.scores)
end

function _train(m::CP, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    map!((y, x) -> Float64(y) - Float64(x), m.scores, Y, vec(X))
    m.abs && map!(abs, m.scores, m.scores)
    sort!(m.scores)
    return nothing
end

function _predict(m::CP, input::Real, prob::Float64)
    return Float64(input) + m.sample_quantile(m.scores, prob)
end

function _predict!(m::CP, output::AbstractVector{<:AbstractFloat}, input::Real, prob::AbstractVector{Float64})::Nothing
    if applicable(m.sample_quantile, m.scores, prob)
        output .= input .+ m.sample_quantile(m.scores, prob)
    else
        map!(p -> _predict(m, input, p), output, prob)
    end
    return nothing
end
