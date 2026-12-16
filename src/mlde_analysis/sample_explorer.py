from pathlib import Path

import numpy as np
import xarray as xr
from papermill.iorw import read_yaml_file

from . import furflex_default_params
from .furflex_data import prep_eval_data


def load_params(params_file: Path | None = None) -> dict:
    params = {
        key: value
        for key, value in vars(furflex_default_params).items()
        if not key.startswith("_")
    }
    if params_file is not None:
        overrides = read_yaml_file(str(params_file))
        if not isinstance(overrides, dict):
            raise ValueError(f"Expected a mapping in parameter file: {params_file}")
        params.update(overrides)
    return params


def load_eval_data(params: dict) -> dict[str, xr.Dataset]:
    datasets, _, _ = prep_eval_data(
        params["sample_configs"],
        params["dataset_configs"],
        params["derived_variables_config"],
        params["eval_vars"],
        params["split"],
        exclude_days=params["exclude_days"],
        ensemble_members=params["ensemble_members"],
        samples_per_run=params["samples_per_run"],
        target_sim_key=params["target_sim_key"],
    )
    return datasets


def available_dates(ds: xr.Dataset) -> list[str]:
    return sorted(set(ds.time.dt.strftime("%Y-%m-%d").values.tolist()))


def select_day(
    ds: xr.Dataset,
    date: str,
    ensemble_member: str,
    sample_index: int,
    models: list[str],
) -> xr.Dataset:
    if not models:
        raise ValueError("Select at least one model.")
    dates = ds.time.dt.strftime("%Y-%m-%d").values
    indices = np.flatnonzero(dates == date)
    if not indices.size:
        raise ValueError(f"No data available for {date}.")
    return ds.sel(ensemble_member=ensemble_member, model=models).isel(
        sample_id=sample_index, time=indices
    )


def precipitation_means(ds: xr.Dataset, hours: int, source: str) -> xr.DataArray:
    if hours not in (1, 3, 6):
        raise ValueError("Averaging window must be 1, 3, or 6 hours.")
    if ds.sizes["time"] == 0:
        raise ValueError("No time steps available for the selected day.")
    if hours != 1:
        ds = ds.resample(time=f"{hours}h").mean(keep_attrs=True)
    return xr.concat(
        [
            ds["target_pr"].expand_dims(model=[f"Simulation ({source})"]),
            ds["pred_pr"],
        ],
        dim="model",
    )
