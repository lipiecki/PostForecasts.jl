"""
    Normal([type::Type{F}=Float64]; zeromean::Bool=false) where {F<:AbstractFloat}
Creates a `Normal{F}<:UniPostModel{F}<:PostModel{F}` model for normal error distribution. Optional keyword argument `zeromean` specifies whether to assume a zero mean.
"""
struct Normal{F<:AbstractFloat} <: UniPostModel{F}
    μ::Base.RefValue{F}
    σ::Base.RefValue{F}
    zeromean::Bool

    Normal(::Type{F}; zeromean::Bool=false) where {F<:AbstractFloat} = new{F}(Ref{F}(0.0), Ref{F}(1.0), zeromean)
end

Normal(;zeromean::Bool=false) = Normal(Float64, zeromean=zeromean)

function getmodel(::Type{F}, method::Union{Val{:normal}, Val{:zeronormal}}, params::Vararg) where {F<:AbstractFloat}
    isempty(params) || _check_window(first(params))
    return Normal(F; zeromean=method isa Val{:zeronormal})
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

function _train(m::Normal, X::AbstractVecOrMat{<:Number}, Y::AbstractVector{<:Number})::Nothing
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

function _predict(m::Normal{F}, input::Number, prob::AbstractFloat) where {F<:AbstractFloat}
    return input + getmean(m) + getstd(m)*(sqrt(2)*erfinv(2*prob - 1))
end

function _predict(m::Normal{F}, input::Number, prob::AbstractVector{<:AbstractFloat}) where {F<:AbstractFloat}
    output = Vector{F}(undef, length(prob))
    for j in eachindex(output)
        output[j] = _predict(m, input, prob[j])
    end
    return output
end

function _predict!(m::Normal, output::AbstractVector{<:AbstractFloat}, input::Number, prob::AbstractVector{<:AbstractFloat})::Nothing
    for j in eachindex(output)
        output[j] = _predict(m, input, prob[j])
    end
    return nothing
end

function _predict!(m::Normal, output::AbstractVector{<:AbstractFloat}, input::AbstractVector{<:Number}, prob::AbstractVector{<:AbstractFloat})::Nothing
    for j in eachindex(output)
        output[j] = _predict(m, input[begin], prob[j])
    end
    return nothing
end
