"""
    shapley(fs::AbstractVector{<:T}, agg::Function, payoff::Function[, ∅::AbstractFloat]) where T<:Union{PointForecasts, QuantForecasts}
Calculate Shapley values for the forecasters in `fs`. Each nonempty coalition, including a single forecaster, is evaluated as `payoff(agg(coalition))`.

Optional argument `∅` is the payoff value for an empty coalition. If not provided, empty coalition is excluded from calculations.

Return a vector of Shapley values corresponding to each forecaster in `fs`.
"""
function shapley(fs::AbstractVector{<:T}, agg::Function, payoff::Function, ∅::Union{Nothing, AbstractFloat}=nothing) where T<:Union{PointForecasts, QuantForecasts}
    m = length(fs)
    vals = zeros(m)
    value(S) = payoff(agg(fs[eachindex(fs)[S]]))

    if !isnothing(∅)
        for i in 1:m
            vals[i] = value([i]) - ∅
        end
    end

    for s in 1:m-1
        denominator = binomial(m-1, s)
        for coalition in combinations(1:m, s)
            coalition_payoff = value(coalition)
            for i in 1:m
                if i ∉ coalition
                    vals[i] += (value([coalition; i]) - coalition_payoff) / denominator
                end
            end
        end
    end

    return vals ./ m
end
