"""
    train(m, X::AbstractVecOrMat{<:Number}, Y::AbstractVector{<:Number})
Calibrate the model `m` on the covariates `X` and responses `Y`.

In general, `X` should be a vector or a matrix, which columns correspond to respective regressors.
Training requires at least two observations. The number of regressors must match the specification of the model.
"""
function train(m::UniPostModel, X::AbstractVecOrMat{<:Number}, Y::AbstractVector{<:Number})::Nothing
    Base.require_one_based_indexing(X, Y)
    size(X, 2) == 1 || throw(ArgumentError("model `m` requires a single regressor"))
    size(X, 1) == length(Y) || throw(ArgumentError("lengths of `X` and `Y` do not match"))
    _check_window(length(Y))
    matchwindow(m, length(Y)) || throw(ArgumentError("length of `X` and `Y` does not match model specification"))
    _train(m, X, Y)
end

function train(m::MultiPostModel, X::AbstractVector{<:Number}, Y::AbstractVector{<:Number})::Nothing
    Base.require_one_based_indexing(X, Y)
    length(X) == length(Y) || throw(ArgumentError("lengths of `X` and `Y` do not match"))
    _check_window(length(Y))
    matchwindow(m, size(X, 1)) || throw(ArgumentError("length of `X` and `Y` does not match model specification"))
    nreg(m) == 1 || throw(ArgumentError("model `m` requires $(nreg(m)) regressors, but one was provided"))
    _train(m, X, Y)
end

function train(m::MultiPostModel, X::AbstractMatrix{<:Number}, Y::AbstractVector{<:Number})::Nothing
    Base.require_one_based_indexing(X, Y)
    size(X, 1) == length(Y) || throw(ArgumentError("lengths of `X` and `Y` do not match"))
    _check_window(length(Y))
    matchwindow(m, size(X, 1)) || throw(ArgumentError("length of `X` and `Y` does not match model specification"))
    nreg(m) == size(X, 2) || throw(ArgumentError("model `m` requires $(nreg(m)) regressors, but $(size(X, 2)) were provided"))
    _train(m, X, Y)
end
