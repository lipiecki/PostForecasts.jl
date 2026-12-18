# Models
**PostForecasts.jl** provides several model families for turning point predictions into probabilistic forecasts.

- Normal error distribution
- Conformal Prediction (and Historical Simulation)
- Isotonic Distributional Regression
- Quantile Regression
- GARCH

Every model requires at least two observations in its training window. Models accept real-valued training data and use `Float64` internally. Construct models without a precision argument, for example `QR(100, 2, [0.25, 0.75])`.

`predict` returns a `Float64` or a vector of `Float64` values. `predict!` writes to the supplied output buffer. `point2quant` and `conformalize` preserve the precision of predictions and observations. Probability levels are always stored as `Float64`.

Every model belongs to the `PostModel` supertype. Models that work exclusively with a single point forecast as a regressor are of type `UniPostModel`, while models that support multiple regressors are of type `MultiPostModel`.

## Normal error distribution
The naive model for probabilistic forecasting, which assumes normally distributed errors of point forecasts.

The predictive distribution conditional on point forecast $\hat{y}$ is a Gaussian $\mathcal{N}(\hat{y} + \mu, \sigma)$, where $\mu$ and $\sigma$ are mean and sample standard deviation of errors in the training window.

The $\tau$-th quantile conditional on $\hat{y}$ of such parameterized distribution can be obtained via an analytic expression:

$\hat{q}_{\tau|\hat{y}} = \hat{y} + \mu + \sigma \sqrt{2} \cdot \text{erf}^{-1} (2\tau - 1).$

```@docs
Normal
getmean
getstd
```

## Conformal prediction and historical simulation
Conformal Prediction (CP) is a machine learning framework for computing prediction intervals based on the outputs of an arbitrary point forecasting model. The implemented method corresponds to inductive conformal prediction [(Papadopoulos et al., 2002)](https://doi.org/10.1007/3-540-36755-1_29) and is analogous to the approach of [Kath and Ziel (2021)](https://doi.org/10.1016/j.ijforecast.2020.09.006). 

In the training step, the non-conformity scores $\lambda_i$ are calculated on the training set $(\hat{y}_i, y_i)_{i\in\text{training window}}$ as $\lambda_i := |\hat{y}_i - y_i|$.

In the prediction step, the $\tau$-th quantile conditional on $\hat{y_t}$ is obtained by shifting the prediction by an appropriate sample quantile of non-conformity scores:

$\hat{q}_{\tau|\hat{y}} = \hat{y} - \mathbf{1}_{\{\tau < 0.5\}} Q_{1 - 2\tau}(\lambda) + \mathbf{1}_{\{\tau > 0.5\}} Q_{2\tau - 1}(\lambda),$

where $Q_{\alpha}(\lambda)$ is the $\alpha$-th sample quantile of non-conformity scores from the training window. Although the intervals in the form of $[\hat{y} - Q_{\alpha}(\lambda), \hat{y} +Q_{\alpha}(\lambda)]$ are valid $\alpha$ prediction intervals without any requirements on the underlying distribution, translating them into quantiles requires the assumption of symmetrically distributed errors.

However, it is also possible to use conformal prediction to obtain non-symmetric distributions, by using signed errors $\lambda_i := y_i - \hat{y}_i$. Then, in the prediction step $\tau$-th quantile conditional on $\hat{y_t}$ is computed as:

$\hat{q}_{\tau|\hat{y}} = \hat{y} + Q_{\tau}(\lambda),$

the method that predates conformal prediction and is widely known as Historical Simulation (HS) [(Hendricks, 1996)](http://dx.doi.org/10.2139/ssrn.1028807).

```@docs
CP
getscores
```

### Sample quantile methods

Use [`set_hyperparam`](@ref) to select how `CP` computes quantiles of its calibration scores. The setting also applies to `point2quant` with `:cp`, `:hs`, `:fhs` or `:sfhs` and to `conformalize` and `conformalize!`.

| `:sample_quantile` | Computation |
| --- | --- |
| `:interp` (default) | Linearly interpolates between sorted scores using Julia's `Statistics.quantile`. The `:quantile_alpha` and `:quantile_beta` hyperparameters control the interpolation and both default to `1.0`. |
| `:emp` | Selects sorted scores by rank, using a small sample correction. |

For `:emp`, let `n` be the number of sorted calibration scores and `p` the requested forecast quantile level. Ranks are one-based and clamped to `1:n`. Both modes treat probabilities approximately equal to `0.5` as the midpoint.

- With absolute scores (`:cp` and `:sfhs`), use `ceil((n + 1) * abs(2p - 1))`. Subtract the selected score below `0.5`, add it above `0.5`, and return the point forecast at `0.5`.
- With signed scores (`CP(n; abs=false)`, `:hs`, `:fhs`, `conformalize`, and `conformalize!`), add the score at rank `n + 1 - ceil((n + 1) * (1 - p))` below `0.5` or `ceil((n + 1) * p)` above `0.5`. At `0.5`, add the sample median.

Both methods convert probabilities to `Float64` before computing ranks. A rank within `(n + 1) * eps(Float64)` above an integer is rounded down to that integer. Converting a lower-precision probability preserves its represented value, so `0.8f0` and `0.8` can select different ranks. Use `getprob(qf)` to reuse the levels stored in a forecast.

For FHS and SFHS, the selected correction is multiplied by the forecast standard deviation before it is added to the point forecast.

Complementary levels select mirrored ranks, so signed scores symmetric about zero give symmetric corrections around the point forecast. For example, with scores `-3:3`, the levels `0.25` and `0.75` select ranks 2 and 6, giving corrections of `-2` and `+2`.

```julia
using PostForecasts

# Use interpolation with the package defaults.
set_hyperparam(:sample_quantile, :interp)
set_hyperparam(:quantile_alpha, 1.0)
set_hyperparam(:quantile_beta, 1.0)
interpolated_cp = CP(100)

# Use rank-based quantiles with signed scores for historical simulation.
set_hyperparam(:sample_quantile, :emp)
empirical_hs = CP(100; abs=false)
```

These settings are package-wide. Each `CP` instance captures them when constructed, so set them before creating a model or calling `point2quant`, `conformalize`, or `conformalize!`. Use [`get_hyperparam`](@ref) to inspect the current settings.

## Isotonic distributional regression
Isotonic Distributional Regression [(IDR, Henzi et al., 2021)](https://doi.org/10.1111/rssb.12450) estimates conditional distributions whose quantiles are non-decreasing in the regressor. The $n$ pairs $(\hat{y}_i, y_i)$ in the training window are first sorted by increasing point forecast $\hat{y}_i$. For distinct regressor values $\hat{y}_1 < \cdots < \hat{y}_n$, the fitted conditional cumulative distribution functions (CDFs) $\hat{F}_i(z) = \hat{F}(z \mid \hat{y}_i)$ are given by

$\hat{F}_i(z) = \min_{k=1,\ldots,i} \max_{j=k,\ldots,n} \frac{1}{j-k+1}\sum_{l=k}^{j} \mathbb{1}\{y_l \leq z\}.$

The implementation groups adjacent regressor values that are approximately equal (`≈`) after sorting. It computes the empirical CDF of the responses in each group and weights each group by its number of observations when pooling groups.

For a new point forecast $\hat{y}$ between consecutive regressor values $\hat{y}_i$ and $\hat{y}_{i+1}$ returned by `getx`, the conditional CDF is interpolated linearly.

$\hat{F}(z \mid \hat{y}) = \frac{\hat{y}_{i+1} - \hat{y}}{\hat{y}_{i+1} - \hat{y}_i}\hat{F}_i(z) + \frac{\hat{y}-\hat{y}_i}{\hat{y}_{i+1} - \hat{y}_i}\hat{F}_{i+1}(z).$

Outside the fitted regressor range, IDR uses the CDF at the nearest endpoint. The quantiles stored in `QuantForecasts` are obtained by inverting the conditional CDF at the requested probability levels.

$\hat{q}_{\tau \mid \hat{y}} = \min\{z : \hat{F}(z \mid \hat{y}) \geq \tau\}.$

When `PointForecasts` contains multiple forecasts, the package fits a separate univariate IDR model for each regressor. All models share the same response values returned by `gety`, so their conditional CDFs are averaged at each response value before extracting the quantiles. The package does not fit a joint multivariate IDR model.

The implemented IDR estimation uses abridged pool-adjacent-violators algorithm introduced by [Henzi et al. (2022)](https://doi.org/10.1007/s11009-022-09937-2).

```@docs
IDR
getcdf
getx
gety
```

## Quantile regression
Quantile Regression Averaging [(QRA; Nowotarski and Weron, 2014)](https://doi.org/10.1007/s00180-014-0523-0) is a well-established method in for obtaining probabilistic forecasts of electricity prices and load. It learns conditional quantiles as linear combination of $m$ point forecasts:

$\hat{q}_{\tau|\hat{y}^{(1)}, ..., \hat{y}^{(m)}} = \beta^{(\tau)}_0 + \beta^{(\tau)}_1\hat{y}^{(1)} + ... + \beta^{(\tau)}_m\hat{y}^{(m)}.$

The coefficients $\beta^{(\tau)}_{0...m}$ are selected to minimize the pinball loss on the training window and estimated by solving a linear programming problem. PostForecasts.jl uses JuMP and HiGHS to solve the linear programs.

Apart from the standard QRA introduced by [Nowotarski and Weron (2014)](https://doi.org/10.1007/s00180-014-0523-0), **PostForecasts.jl** allows to readily compute Quantile Regression Machine [(QRM; Marcjasz et al., 2020)](https://doi.org/10.1016/j.ijforecast.2019.07.002) and Quantile Regression with probability or quantile averaging [(Uniejewski et al., 2019)](https://doi.org/10.1016/j.eneco.2018.02.007). See [*Different flavors of quantile regression*](https://lipiecki.github.io/PostForecasts.jl/dev/examples/#Different-flavors-of-quantile-regression) for details.

```@docs
QR
getweights
getquantprob
```

### Isotonic quantile regression
```@docs
iQR
```

### Lasso quantile regression
```@docs
LassoQR
getlambdas
```

### Smoothed quantile regression
```@docs
SQR
iSQR
```

## Generalized Autoregressive Conditional Heteroskedasticity
Generalized Autoregressive Conditional Heteroskedasticity [(GARCH; Bollerslev, 1986)](https://doi.org/10.1016/0304-4076(86)90063-1) is a seminal model for modeling time-varying volatility in financial markets. **PostForecasts.jl** implements GARCH(1,1) specification, given by:

$$\hat{\sigma}^2_{t}=\alpha\hat{\sigma}^2_{t-1}+\beta\varepsilon^2_{t-1}+\omega,$$

where $\hat{\sigma}^2_{t}$ is the conditional prediction error variance at time $t$, $\varepsilon_{t-1}$ is the forecast error at the previous time step and $\alpha$, $\beta$ and $\omega$ are the model parameters. 

Parameters are estimated by maximum likelihood under the assumption that forecast errors are conditionally normal, $\varepsilon_t \sim \mathcal{N}(0, \hat{\sigma}^2_t)$. The variance intercept $\omega$ is set by volatility targeting.

$$\omega=\bar{\sigma}^2(1-\alpha-\beta),$$

Here $\bar{\sigma}^2$ is the mean squared forecast error in the calibration window.

Optimization is handled with the `NLopt` library, the default algorithm is set by the hyperparameter `:garch_solver`, see [NLopt docs](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/#mma-method-of-moving-asymptotes-and-ccsa) for details.



### Multi-Step-Ahead Forecasting
When the error $\varepsilon_t$ is still unknown, the model uses its conditional second moment, $\mathbb{E}[\varepsilon_t^2]=\hat{\sigma}_t^2$, to forecast the variance one step ahead.

$$\hat{\sigma}^2_{t+1}=(\alpha+\beta)\hat{\sigma}^2_{t} + \omega$$

When calling `predict` directly, call [`advance!`](@ref) between forecast horizons to apply this update. `point2quant` advances the model automatically between time steps and refits it on the requested schedule.

### Quantile Forecasts
The `filter` and `abs` keywords select how GARCH converts forecast error volatility into quantiles. FHS and SFHS use the same [sample quantile methods](#Sample-quantile-methods) as CP. Set the hyperparameters before constructing the model.

- `filter=false` (default, `:garch`) adds quantiles of $\mathcal{N}(0, \hat{\sigma}^2_t)$ to the point forecast.
- `filter=true, abs=false` (`:fhs`) uses sample quantiles of signed standardized forecast errors, scales them by $\hat{\sigma}_t$, and adds them to the point forecast.
- `filter=true, abs=true` (`:sfhs`) uses sample quantiles of absolute standardized forecast errors to form symmetric quantiles around the point forecast, scaled by $\hat{\sigma}_t$.

```@docs
GARCH
getparams
```

## Training and prediction
```@docs
train
predict
predict!
advance!
```
