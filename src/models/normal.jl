"""
    Normal(; zeromean::Bool=false)
Creates a `Normal<:UniPostModel<:PostModel` model for normal error distribution. Optional keyword argument `zeromean` specifies whether to assume a zero mean.
"""
struct Normal <: UniPostModel
    μ::Base.RefValue{Float64}
    σ::Base.RefValue{Float64}
    zeromean::Bool

    Normal(; zeromean::Bool=false) = new(Ref(0.0), Ref(1.0), zeromean)
end

function getmodel(method::Union{Val{:normal}, Val{:zeronormal}}, params::Vararg)
    isempty(params) || _check_window(first(params))
    return Normal(; zeromean=method isa Val{:zeronormal})
end

"""
    getmean(m::Normal)
Return the mean of the forecast error distribution fitted by `m`. Add this value to the point forecast to obtain the predictive mean.
"""
function getmean(m::Normal)
    return m.μ[]
end

"""
    getstd(m::Normal)
Return the standard deviation of the distribution from model `m`.
"""
function getstd(m::Normal)
    return m.σ[]
end

function _train(m::Normal, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    n = length(Y)
    if m.zeromean
        m.μ[] = 0
        m.σ[] = sqrt(sum(abs2, Y .- @view(X[:]))/n)
    else
        m.μ[] = sum(Y)/n - sum(X)/n
        m.σ[] = sqrt(sum(abs2, Y .- @view(X[:]) .- m.μ)/(n - 1))
    end
    return nothing
end

function _predict(m::Normal, input::Real, prob::Float64)
    return input + getmean(m) + getstd(m)*(sqrt(2)*erfinv(2prob - 1))
end
