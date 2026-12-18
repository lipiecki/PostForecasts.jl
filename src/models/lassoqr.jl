"""
    LassoQR(n::Integer, r::Integer, prob::Union{AbstractFloat, AbstractVector{<:AbstractFloat}}; kwargs...)
Creates a `LassoQR<:MultiPostModel<:PostModel` model for lasso-estimated quantile regression to be trained on `n` observations with `r` forecasts (regressors), fitting quantiles at probabilities specified by `prob`.

Training requires at least two observations. If every candidate fails for a quantile, training raises an error.
A constant response gives a constant forecast with zero penalty.

## Optional keyword arguments
- `nlambdas::Integer` is the number of candidates in the regularization path and must be positive. The default value is set by the hyperparameter `:nlambdas`.
- `minlambda::AbstractFloat` is the relative minimum regularization strength. It must be finite and positive, except that `nlambdas=1, minlambda=0.0` fits an unpenalized regression. The default value is set by the hyperparameter `:minlambda`.
"""
struct LassoQR <: MultiPostModel
    prob::Vector{Float64} # vector of probabilities for which quantile regressions are fitted
    probtype::Type
    W::Matrix{Float64} # weights of quantile regressions

    # z-score parameters
    zmean::Vector{Float64}
    zstd::Vector{Float64}

    # variables for constructing a linear programming problem
    solutions::Vector{Float64}
    h::Vector{Float64}
    H::Matrix{Float64}
    lambda_fractions::Vector{Float64}
    optimal_lambda::Vector{Float64}
    lpmodel::JuMP.Model

    function LassoQR(n::Integer, r::Integer, prob::AbstractVector{<:AbstractFloat};
        nlambdas::Integer=get_hyperparam(:nlambdas), minlambda::AbstractFloat=get_hyperparam(:minlambda))
        _check_window(n)
        nlambdas >= 1 || throw(ArgumentError("`nlambdas` must be positive"))
        minimum_fraction = Float64(minlambda)
        isfinite(minimum_fraction) && minimum_fraction >= 0 ||
            throw(ArgumentError("`minlambda` must be finite and non-negative"))
        nlambdas > 1 && iszero(minimum_fraction) &&
            throw(ArgumentError("`minlambda` must be positive for a logarithmic path"))
        fractions = nlambdas == 1 ? [minimum_fraction] :
            exp.(range(0.0, log(minimum_fraction), length=nlambdas))
        levels = _quantile_levels(prob)
        lpmodel = _highs_model()
        new(levels, eltype(prob),
            Matrix{Float64}(undef, r + 1, length(prob)),
            Vector{Float64}(undef, r + 1),
            Vector{Float64}(undef, r + 1),
            Vector{Float64}(undef, 2(r + 1 + n)),
            Vector{Float64}(undef, 2(r + 1 + n)),
            Matrix{Float64}(undef, n, 2(r + 1 + n)),
            fractions,
            Vector{Float64}(undef, length(prob)),
            lpmodel)
    end
    LassoQR(n::Integer, r::Integer, prob::AbstractFloat; kwargs...) = LassoQR(n, r, [prob]; kwargs...)
end

getmodel(::Val{:lassoqr}, n, r, prob) = LassoQR(n, r, prob)

matchwindow(m::LassoQR, window::Integer) = size(m.H, 1) == window

function getweights(m::LassoQR)
    return copy(m.W)
end

"""
    getlambdas(m::LassoQR)
Return a copy of the regularization strengths selected by BIC after training `m`, in the same order as `getquantprob(m)`.
"""
function getlambdas(m::LassoQR)
    return copy(m.optimal_lambda)
end

function getquantprob(m::LassoQR)
    return copy(m.prob)
end

function nreg(m::LassoQR)
    return size(m.W, 1) - 1 # -1 to discount the intercept
end

function _train(m::LassoQR, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    H, h = m.H, m.h
    n, d = ndims(X) > 1 ? size(X) : (length(X), 1)
    _standardization_params!(m, X, Y)
    if iszero(m.zstd[end])
        fill!(m.W, 0)
        fill!(m.optimal_lambda, 0)
        return nothing
    end

    d += 1 # for the intercept
    fill!(H, 0.0)
    fill!(h, 0.0)
    empty!(m.lpmodel)
    for i in 1:n
        H[i, d] = 1.0
        H[i, 2d] = -1.0
        H[i, 2d+i] = 1.0
        H[i, 2d+n+i] = -1.0
        for j in 1:d-1
            z = (X[i, j] - m.zmean[j]) / m.zstd[j]
            H[i, j] = z
            H[i, d+j] = -z
        end
    end
    @variable(m.lpmodel, x[axes(H, 2)] >= 0)
    @constraint(m.lpmodel, [j in 1:n], sum(H[j, i]*x[i] for i in axes(H, 2)) == (Y[j]-m.zmean[end])/m.zstd[end])
    for (p, α) in enumerate(m.prob)
        h[2d+1:2d+n] .= α
        h[2d+n+1:2d+2n] .= 1.0 - α
        bic = Inf
        selected = false

        # construct a regularization path
        maxlambda = -Inf
        sample_quantile = quantile(Y, α, alpha=1, beta=1)
        @views for j in 1:d-1
            maxlambda = max(maxlambda, abs(sum(H[i, j]*(α - (Y[i] <= sample_quantile)) for i in 1:n)))
        end

        m.solutions .= 0.0
        q = (sample_quantile - m.zmean[end])/m.zstd[end]
        if q > 0
            m.solutions[d] = q
        else
            m.solutions[2d] = -q
        end

        ncandidates = iszero(maxlambda) ? 1 : length(m.lambda_fractions)
        for k in 1:ncandidates
            λ = maxlambda * m.lambda_fractions[k]
            isfinite(λ) || continue
            h[1:d-1] .= λ
            h[d+1:2d-1] .= λ
            if p > 1
                foreach(i -> set_start_value(x[i], m.solutions[i]), eachindex(m.solutions))
            end
            @objective(m.lpmodel, Min, sum(h.*x))
            JuMP.optimize!(m.lpmodel)
            JuMP.is_solved_and_feasible(m.lpmodel) || continue
            candidate = JuMP.value.(x)
            all(isfinite, candidate) || continue
            loss = abs(sum(candidate[i] * h[i] for i in 2d+1:2d+2n))
            active = count(i -> abs(candidate[i] - candidate[d+i]) > sqrt(eps(Float64)), 1:d-1)
            current_bic = log(loss) + log(d) * (active + 1) * log(n) / (2n)
            if current_bic < bic
                selected = true
                bic = current_bic
                m.optimal_lambda[p] = λ
                m.solutions .= candidate
                for i in 1:d
                    m.W[i, p] = candidate[i] - candidate[d+i]
                end
            end
        end
        selected || error("LassoQR found no valid solution for quantile $α")
    end
    _zero_constant_weights!(m)
    return nothing
end
