"""
    SQR(n::Integer, r::Integer, prob::Union{AbstractFloat, AbstractVector{<:AbstractFloat}}; kwargs...)
Creates a `SQR<:MultiPostModel<:PostModel` model for smoothed quantile regression to be trained on `n` observations with `r` forecasts (regressors), fitting quantiles at probabilities specified by `prob`.

Training requires at least two observations. SQR retains the initial quantile regression fit when
the smoothing bandwidth is negligible. If smoothing stops before convergence, training warns
and uses the returned coefficients. If any coefficient is NaN, training warns and retains the initial QR fit.

## Optional keyword arguments
- `abstol::Float64` specifies the absolute tolerance for the optimization algorithm. The default value is set by the hyperparameter `:abstol`.
- `reltol::Float64` specifies the relative tolerance for the optimization algorithm. The default value is set by the hyperparameter `:reltol`.
- `maxeval::Int` specifies the maximum number of evaluations for the optimization algorithm. The default value is set by the hyperparameter `:maxeval`.
- `nloptalg::Symbol` specifies the optimization algorithm to be used. The default value is set by the hyperparameter `:sqr_solver`.
"""
struct SQR <: MultiPostModel
    prob::Vector{Float64} # vector of probabilities for which quantile regressions are fitted
    probtype::Type
    W::Matrix{Float64} # weights of quantile regressions

    # z-score parameters
    zmean::Vector{Float64}
    zstd::Vector{Float64}

    residuals::Vector{Float64}

    # variables for constructing a linear programming problem
    solutions::Vector{Float64}
    h::Vector{Float64}
    H::Matrix{Float64}
    bounds::Vector{Float64}
    lpmodel::JuMP.Model

    # variables for nonlinear optimization of the smoothing step
    params::Vector{Float64}
    opt::Opt

    function SQR(n::Integer, r::Integer, prob::AbstractVector{<:AbstractFloat};
            abstol::Float64=get_hyperparam(:abstol), reltol::Float64=get_hyperparam(:reltol),
            maxeval::Int=get_hyperparam(:maxeval), nloptalg::Symbol=get_hyperparam(:sqr_solver))

        _check_window(n)
        levels = _quantile_levels(prob)
        lpmodel = _highs_model()

        opt = NLopt.Opt(nloptalg, r + 1)
        NLopt.xtol_abs!(opt, abstol)
        NLopt.xtol_rel!(opt, reltol)
        NLopt.nlopt_set_maxeval(opt, maxeval)

        new(levels, eltype(prob),
            Matrix{Float64}(undef, r + 1, length(prob)),
            Vector{Float64}(undef, r + 1),
            Vector{Float64}(undef, r + 1),
            Vector{Float64}(undef, n),
            Vector{Float64}(undef, r + 1 + 2n),
            Vector{Float64}(undef, r + 1 + 2n),
            Matrix{Float64}(undef, n, r + 1 + 2n),
            [fill(-Inf, r + 1); zeros(2n)],
            lpmodel,
            Vector{Float64}(undef, r + 1),
            opt
        )
    end

    SQR(n::Integer, r::Integer, prob::AbstractFloat; kwargs...) = SQR(n, r, [prob]; kwargs...)
end

"""
    iSQR(n, r, prob)
Create an isotonic smoothed quantile regression model with nonnegative regressor weights and an unrestricted intercept. The positional arguments are the same as for `SQR`. See [Lipiecki & Uniejewski (2025)](https://arxiv.org/abs/2507.15079).
"""
function iSQR(args...)
    isqr = SQR(args...)
    isqr.bounds[1:nreg(isqr)] .= 0.0
    NLopt.lower_bounds!(isqr.opt, [zeros(nreg(isqr)); -Inf])
    return isqr
end

getmodel(::Val{:sqr}, n, r, prob) = SQR(n, r, prob)

getmodel(::Val{:isqr}, n, r, prob) = iSQR(n, r, prob)

matchwindow(m::SQR, window::Integer) = size(m.H, 1) == window

function getweights(m::SQR)
    return copy(m.W)
end

function getquantprob(m::SQR)
    return copy(m.prob)
end

function nreg(m::SQR)
    return size(m.W, 1) - 1 # -1 to discount the intercept
end

function _objective_sqr(params::Vector, level::Real, bandwidth::Real, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})
    loss = 0.0
    for i in eachindex(Y)
        @views residual = Y[i] - dot(X[i, :], params[1:end-1]) - params[end]
        loss += bandwidth*normal_pdf(-residual/bandwidth) + residual*(level - normal_cdf(-residual/bandwidth))
    end
    return loss/length(Y)
end

function _train(m::SQR, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    H, h = m.H, m.h
    n, d = ndims(X) > 1 ? size(X) : (length(X), 1)
    _standardization_params!(m, X, Y)
    if iszero(m.zstd[end])
        fill!(m.W, 0)
        return nothing
    end

    d += 1 # for the intercept
    targets = (Y .- m.zmean[end]) ./ m.zstd[end]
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
            z = (X[i, j] - m.zmean[j]) / m.zstd[j]
            H[i, j] = z
        end
    end
    @variable(m.lpmodel, x[i=axes(H, 2)] >= m.bounds[i])
    @constraint(m.lpmodel, [j in 1:n], sum(H[j, i]*x[i] for i in axes(H, 2)) == targets[j])
    for (p, α) in enumerate(m.prob)
        # standard quantile regression
        h[d+1:d+n] .= α
        h[d+n+1:d+2n] .= 1.0 - α
        if p > 1
            foreach(i -> set_start_value(x[i], m.solutions[i]), eachindex(m.solutions))
        end
        @objective(m.lpmodel, Min, sum(h.*x))
        JuMP.optimize!(m.lpmodel)
        JuMP.is_solved_and_feasible(m.lpmodel) ||
            error("SQR failed to fit quantile $α ($(JuMP.termination_status(m.lpmodel)))")
        m.solutions .= JuMP.value.(x)
        all(isfinite, m.solutions) || error("SQR obtained a non-finite solution for quantile $α")
        for i in 1:d
            m.W[i, p] = m.solutions[i]
        end

        # smoothing step
        m.residuals .= targets
        @views foreach(i -> m.residuals[i] -= dot(H[i, 1:d-1], m.W[1:d-1, p]), 1:n)
        m.residuals .-= m.W[end, p]
        sigma_res = sqrt(sum(abs2, m.residuals .- mean(m.residuals))/(n-1))
        sigma_res = min(
            sigma_res,
            (quantile(m.residuals, 0.75) - quantile(m.residuals, 0.25))/1.34898
        )
        bandwidth = 0.9*sigma_res*n^(-0.2)
        bandwidth <= sqrt(eps(Float64)) && continue
        f(u) = _objective_sqr(u, m.prob[p], bandwidth, @views(H[:, 1:d-1]), targets)
        foreach(i -> m.params[i] = max(m.opt.lower_bounds[i] + m.opt.xtol_abs[i], m.W[i, p]), 1:d)
        NLopt.min_objective!(m.opt, _autodiff(f))
        loss, _, ret = NLopt.optimize!(m.opt, m.params)
        _apply_nlopt_result!(view(m.W, :, p), m.params, ret, loss, :SQR; quantile=α)
    end
    _zero_constant_weights!(m)
    return nothing
end
