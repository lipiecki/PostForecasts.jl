# Loading and saving forecasts
With **PostForecasts.jl** you can create `PointForecasts` from delimited files, load and save both `PointForecasts` and `QuantForecasts` in HDF5 format, and explore the bundled datasets.

To make managing files generated with **PostForecasts.jl** easier, HDF5 files containing `PointForecasts` and `QuantForecasts` are saved with `.pointf` and `.quantf` extensions respectively.

```@docs
loaddata
loaddlm
saveforecasts
loadforecasts
loadpointf
loadquantf
```
