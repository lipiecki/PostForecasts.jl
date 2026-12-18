# helper functions that are not exported with the package, intended for internal use, may lack argument validation

equidistant(n::Integer) = (1:n) ./ (n + 1)

"""
    isunique(X::Vector{<:Integer})
Return `true` if vector `X` contains only unique values, otherwise return `false`.
"""
function isunique(X::AbstractVector{<:Integer})
    iterated = Set{eltype(X)}()
    for x in X
        if x ∈ iterated
            return false
        else
            push!(iterated, x)
        end
    end
    return true
end

function _check_levels(prob)
    isempty(prob) && throw(ArgumentError("provide at least one quantile level"))
    issorted(prob) || throw(ArgumentError("quantile levels must be sorted"))
    0 < first(prob) && last(prob) < 1 || throw(ArgumentError("quantile levels must be in (0, 1)"))
    return prob
end

_quantile_levels(prob) = _check_levels(Vector{Float64}(prob))

_floatdata(x::AbstractArray{Float64}) = x
_floatdata(x::AbstractArray{<:Real}) = Float64.(x)

function _check_window(n::Integer)
    n >= 2 || throw(ArgumentError("the training window must contain at least two observations"))
    return nothing
end

function _forecast_bounds(f::Forecasts, window::Integer, start, stop)
    _check_window(window)
    window < length(f) || throw(ArgumentError("`window` must be smaller than the series length"))
    first = isnothing(start) ? firstindex(f) + window : findindex(f, start)
    last = isnothing(stop) ? lastindex(f) : findindex(f, stop)
    first > window || throw(ArgumentError("fewer than $window observations precede `start`"))
    first <= last || throw(ArgumentError("`start` must not follow `stop` in the series"))
    return first, last
end

function _standardization_params(x::AbstractVector{<:Real}; zeromean::Bool=false)
    n = length(x)
    if !zeromean
        _check_window(n)
        if all(==(first(x)), x)
            μ = float(first(x))
            return μ, zero(μ)
        end
    end
    μ = zeromean ? zero(eltype(x)) : mean(x)
    divisor = zeromean ? n : n - 1
    return μ, sqrt(sum(v -> abs2(v - μ), x) / divisor)
end

function _standardization_params!(m::Union{LassoQR, SQR}, X, Y)
    for j in axes(X, 2)
        μ, σ = _standardization_params(view(X, :, j))
        m.zmean[j] = μ
        m.zstd[j] = iszero(σ) ? one(σ) : σ
    end
    m.zmean[end], m.zstd[end] = _standardization_params(Y)
    return nothing
end

function _zero_constant_weights!(m::Union{LassoQR, SQR})
    for j in 1:nreg(m)
        all(iszero, view(m.H, :, j)) && fill!(view(m.W, j, :), 0)
    end
    return nothing
end

function normal_cdf(x::Real)
    return 0.5 * (1 + erf(x / sqrt(2)))
end

function normal_pdf(x::Real)
    return exp(-0.5 * x^2) / sqrt(2 * π)
end

function _autodiff(f::Function)
    function nlopt_fn(x::Vector, grad::Vector)
        if length(grad) > 0
            ForwardDiff.gradient!(grad, f, x)
        end
        return f(x)
    end
end

function _highs_model()
    model = JuMP.Model(HiGHS.Optimizer, add_bridges=false)
    nthreads = get_hyperparam(:highs_nthreads)
    if nthreads > 0
        Threads.threadid() > 1 && error("configuring HiGHS parallelization is not thread-safe, construct the model in the main thread or set `highs_nthreads` to 0 for default behavior")
        Highs_resetGlobalScheduler(1)
        set_attribute(model, MOI.NumberOfThreads(), nthreads)
    end
    set_silent(model)
    set_string_names_on_creation(model, false)
    return model
end

function _apply_nlopt_result!(initial, candidate, ret::Symbol, loss::Real, model::Symbol; quantile=nothing)
    converged = ret in (:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED)
    if any(isnan, candidate)
        @warn "$model optimization returned NaN parameters ($ret), keeping initial parameters" loss quantile
        return nothing
    end
    if !converged || !isfinite(loss) || !all(isfinite, candidate)
        @warn "$model optimization warning ($ret), using returned parameters" loss quantile
    end
    copyto!(initial, candidate)
    return nothing
end

function _empirical_rank(n, p::Float64, absolute)
    upper = max(p, 1 - p)
    r = (n + 1) * (absolute ? 2upper - 1 : upper)
    tolerance = (n + 1) * eps(Float64)
    rank = r - floor(r) <= tolerance ? floor(Int, r) : ceil(Int, r)
    return clamp(rank, 1, n)
end

function _sample_quantile_generator(absolute::Bool)::Function
    method = get_hyperparam(:sample_quantile)
    if method == :interp
        alpha = get_hyperparam(:quantile_alpha)
        beta = get_hyperparam(:quantile_beta)
        if absolute
            function absolute_quantile(x::AbstractVector{<:Real}, p::Float64)
                p ≈ 0.5 && return 0.0
                q = quantile(x, abs(2p - 1), sorted=true, alpha=alpha, beta=beta)
                return p < 0.5 ? -q : q
            end
            function absolute_quantile(x::AbstractVector{<:Real}, probs::AbstractVector{Float64})
                if all(p -> p ≈ 0.5, probs)
                    return zeros(length(probs))
                end
                levels = map(p -> abs(2p - 1), probs)
                corrections = quantile(x, levels, sorted=true, alpha=alpha, beta=beta)
                return map(probs, corrections) do p, q
                    p ≈ 0.5 ? zero(q) : (p < 0.5 ? -q : q)
                end
            end
            return absolute_quantile
        else
            return (x, p) -> quantile(x, p, sorted=true, alpha=alpha, beta=beta)
        end
    elseif method == :emp
        return function (x::AbstractVector{<:Real}, p::Float64)
            p ≈ 0.5 && return absolute ? 0.0 : median(x)
            rank = _empirical_rank(length(x), p, absolute)
            p > 0.5 && return x[rank]
            return absolute ? -x[rank] : x[end + 1 - rank]
        end
    end
    error("unsupported sample quantile method $(method)")
end
