"""
    QR(n::Integer, r::Integer, prob::Union{AbstractFloat, AbstractVector{<:AbstractFloat}})
Creates a `QR<:MultiPostModel<:PostModel` model for quantile regression to be trained on `n` observations with `r` forecasts (regressors), fitting quantiles at probabilities specified by `prob`.
Training raises an error if any quantile lacks a finite, feasible optimal solution.
"""
struct QR <: MultiPostModel
    prob::Vector{Float64} # vector of probabilities for which quantile regressions are fitted
    probtype::Type
    W::Matrix{Float64} # weights of quantile regressions

    # variables for constructing a linear programming problem
    solutions::Vector{Float64}
    h::Vector{Float64}
    H::Matrix{Float64}
    bounds::Vector{Float64}
    lpmodel::JuMP.Model

    function QR(n::Integer, r::Integer, prob::AbstractVector{<:AbstractFloat})
        _check_window(n)
        levels = _quantile_levels(prob)
        lpmodel = _highs_model()
        new(levels, eltype(prob),
            Matrix{Float64}(undef, r + 1, length(prob)),
            Vector{Float64}(undef, r + 1 + 2n),
            Vector{Float64}(undef, r + 1 + 2n),
            Matrix{Float64}(undef, n, r + 1 + 2n),
            [fill(-Inf, r + 1); zeros(2n)],
            lpmodel)
    end

    QR(n::Integer, r::Integer, prob::AbstractFloat) = QR(n, r, [prob])
end

"""
    iQR(args...)
Creates a `QR` model for isotonic quantile regression, with non-negative slopes and an unrestricted intercept. The arguments `args...` are the same as for `QR`.
"""
function iQR(args...)
    iqr = QR(args...)
    iqr.bounds[1:nreg(iqr)] .= 0.0
    return iqr
end

getmodel(::Val{:qr}, n, r, prob) = QR(n, r, prob)

getmodel(::Val{:iqr}, n, r, prob) = iQR(n, r, prob)

matchwindow(m::QR, window::Integer) = size(m.H, 1) == window

"""
    getweights(m::Union{QR, LassoQR, SQR})
Return a copy of the weight matrix from model `m`.

Each column corresponds to a fitted quantile in the order returned by `getquantprob(m)`. The last row contains the intercepts. For `LassoQR` and `SQR`, the weights are on the standardized scale used for fitting.
"""
function getweights(m::QR)
    return copy(m.W)
end

"""
    getquantprob(m::Union{QR, LassoQR, SQR})
Return a copy of the vector of probabilities corresponding to the quantiles from model `m`.
"""
function getquantprob(m::QR)
    return copy(m.prob)
end

function nreg(m::QR)
    return size(m.W, 1) - 1 # -1 to discount the intercept
end

function _train(m::QR, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    H, h = m.H, m.h
    n, d = ndims(X) > 1 ? size(X) : (length(X), 1)
    d += 1 # for the intercept
    fill!(H, 0.0)
    fill!(h, 0.0)
    empty!(m.lpmodel)
    m.solutions .= 0.0
    m.solutions[1:d-1] .= 1/(d-1)
    for i in 1:n
        H[i, d] = 1.0
        H[i, d+i] = 1.0
        H[i, d+n+i] = -1.0
        for j in 1:d-1
            H[i, j] = X[i, j]
        end
    end
    @variable(m.lpmodel, x[i=axes(H, 2)] >= m.bounds[i])
    @constraint(m.lpmodel, [j in 1:n], sum(H[j, i]*x[i] for i in axes(H, 2)) == Y[j])
    weights = similar(m.W)
    for (p, α) in enumerate(m.prob)
        h[d+1:d+n] .= α
        h[d+n+1:d+2n] .= 1.0 - α
        if p > 1
            foreach(i -> set_start_value(x[i], m.solutions[i]), eachindex(m.solutions))
        end
        @objective(m.lpmodel, Min, sum(h.*x))
        JuMP.optimize!(m.lpmodel)
        JuMP.is_solved_and_feasible(m.lpmodel) ||
            error("QR failed to fit quantile $α ($(JuMP.termination_status(m.lpmodel)))")
        m.solutions .= JuMP.value.(x)
        isfinite(JuMP.objective_value(m.lpmodel)) && all(isfinite, m.solutions) ||
            error("QR obtained a non-finite solution for quantile $α")
        weights[:, p] .= view(m.solutions, 1:d)
    end
    copyto!(m.W, weights)
    return nothing
end
