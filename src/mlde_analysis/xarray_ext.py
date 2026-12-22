from mlde_analysis.distribution import estimate_quantiles
import xarray as xr


@xr.register_dataarray_accessor("mlde")
class MLDEAccessor:
    def __init__(self, xarray_obj):
        self._obj = xarray_obj

    def estimate_quantiles(self, qs, bins=10_000):
        return estimate_quantiles(self._obj, qs, bins=bins)
