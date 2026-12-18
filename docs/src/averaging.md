# Forecast Averaging

## Averaging schemes
To exploit the strong predictive performance of combining predictions from different forecasting models, **PostForecasts.jl** provides averaging schemes for both point and probabilistic forecasts:

All three methods preserve the floating-point type of the input forecasts. Combining `Float32` and `Float64` forecasts yields `Float64`. `paverage` converts requested probability levels to the common forecast type.

```@docs
average
qaverage
paverage
```
