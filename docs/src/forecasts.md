# Forecasts
In **PostForecasts.jl**, `Forecasts` is the common supertype of `PointForecasts` and `QuantForecasts`.

## PointForecasts
`PointForecasts` is a type designed for storing the series of point `pred`ictions (single predictions or prediction pools), along with the `obs`ervations and `id`entifiers (timestamps). The package provides functions for building `PointForecasts` objects from delimited files, averaging point forecasts and calculating error measures.
```@docs
PointForecasts
```
## QuantForecasts
`QuantForecasts` is a type designed for storing the series of probabilistic `pred`ictions, represented as quantiles of predictive distribution corresponding to `prob`ability levels, along with the `obs`ervations and `id`entifiers (timestamps). Probability levels are stored as `Float64` independently of the precision of the predictions and observations. The package provides functions for computing probabilistic forecasts from `PointForecasts` objects, averaging distributions across quantiles or probabilities, and evaluating probabilistic forecasts.
```@docs
QuantForecasts
```
## Position-based indexing and slicing
`PointForecasts` and `QuantForecasts` support position-based indexing and slicing. Accessing a series with a scalar index results in a named tuple, while slicing creates a new `Forecasts` object built from pred, observations and identifiers stored at respective indices.

```julia
pf = loaddata(:epex1);
firstday = pf[1]
#(pred = [46.41906036816662, 45.87372981966579, 46.991437691108096, 46.49406372833302], obs = 47.41, id = 20181227)
firstweek = pf[1:7]
#PointForecasts{Float64, Int64} with a pool of 4 forecasts at 7 timesteps, between 20181227 and 20190102
```

## Label-based indexing and slicing
Since `PointForecasts` and `QuantForecasts` objects have `id` field storing an integer identifier for every timestep, it is posibble to access the elements by providng their `id`entifier values. Use `()` for label-based indexing and slicing. Analogously to positional indices, providing a single label results in a named tuple, while a vector creates a new `Forecasts` object. Additionally, you can provide two labels, `(id1, id2)`, to return `Forecasts` starting at the timestep with identifier `id1` and ending at the timestep with identifier `id2`.

```julia
pf = loaddata(:epex1);
firstday = pf(20181227)
#(pred = [46.41906036816662, 45.87372981966579, 46.991437691108096, 46.49406372833302], obs = 47.41, id = 20181227)
firstweek = pf([20181227, 20181228, 20181229, 20181230, 20181231, 20190101, 20190102])
#PointForecasts{Float64, Int64} with a pool of 4 forecasts at 7 timesteps, between 20181227 and 20190102
firstweek2 = pf(20181227, 20190102) # same as `firstweek`
#PointForecasts{Float64, Int64} with a pool of 4 forecasts at 7 timesteps, between 20181227 and 20190102
```

## Methods
```@docs
findindex
couple
decouple
npred
setpred
getpred
getobs
getid
getprob
viewpred
viewobs
viewid
viewprob
```
