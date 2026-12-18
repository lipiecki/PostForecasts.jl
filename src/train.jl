"""
    train(m, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})
Calibrate the model `m` on the covariates `X` and responses `Y`.

In general, `X` should be a vector or a matrix, which columns correspond to respective regressors.
Training requires at least two observations. The number of regressors must match the specification of the model.
"""
function train(m::PostModel, X::AbstractVecOrMat{<:Real}, Y::AbstractVector{<:Real})::Nothing
    Base.require_one_based_indexing(X, Y)
    size(X, 2) == nreg(m) || throw(ArgumentError("model requires $(nreg(m)) regressors"))
    size(X, 1) == length(Y) || throw(ArgumentError("lengths of X and Y do not match"))
    _check_window(length(Y))
    matchwindow(m, length(Y)) || throw(ArgumentError("training window does not match model specification"))
    _train(m, _floatdata(X), _floatdata(Y))
end
