from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from dask.distributed import Client

from mlde_analysis import STYLES, projection_from_da
from mlde_analysis.sample_explorer import (
    available_dates,
    load_eval_data,
    load_params,
    precipitation_means,
    select_day,
)


PARAMETERS_DIR = (
    Path(__file__).resolve().parents[1] / "nbs/furflex/evaluation/parameters"
)


@st.cache_resource(validate=lambda resource: resource["client"].status == "running")
def local_dask_client():
    return {
        "client": Client(
            processes=False,
            dashboard_address="127.0.0.1:0",
            worker_dashboard_address="127.0.0.1:0",
            set_as_default=False,
        )
    }


st.set_page_config(page_title="Precipitation samples", layout="wide")
st.title("Precipitation samples")

parameter_files = sorted(PARAMETERS_DIR.glob("*.yml"))
config_options = {"Notebook defaults": None} | {
    path.stem: path for path in parameter_files
}
config_name = st.sidebar.selectbox("Configuration", list(config_options))
params = load_params(config_options[config_name])
st.caption(params["desc"])

if "pr" not in params["eval_vars"]:
    st.error("This configuration does not include precipitation (pr).")
    st.stop()

with st.spinner("Loading evaluation data and statistics..."):
    client = local_dask_client()["client"]
    with client.as_current():
        datasets = st.cache_resource(load_eval_data)(params)

if not datasets:
    st.error("The selected configuration has no evaluation datasets.")
    st.stop()

source = st.sidebar.selectbox("Data source", list(datasets))
ds = datasets[source]
if ds.sizes.get("time", 0) == 0:
    st.warning("No matching time steps are available for this source.")
    st.stop()

ensemble = st.sidebar.selectbox("Ensemble member", ds.ensemble_member.values.tolist())
sample_ids = ds["sample_id"].values.tolist()
sample_index = st.sidebar.selectbox(
    "Sample ID",
    range(ds.sizes["sample_id"]),
    format_func=lambda index: str(sample_ids[index]),
)
model_options = ds.model.values.tolist()
models = st.sidebar.multiselect("Models", model_options, default=model_options)
if not models:
    st.info("Select at least one model.")
    st.stop()

date = st.sidebar.selectbox("Date", available_dates(ds))
hours = st.sidebar.selectbox(
    "Mean over", (1, 3, 6), format_func=lambda n: f"{n} hour(s)"
)

with st.spinner("Computing selected samples..."):
    with client.as_current():
        day = select_day(ds, date, ensemble, sample_index, models).compute()
    plot_data = precipitation_means(day, hours, source)

st.subheader(f"{date}: {hours}-hour mean precipitation")
projection = projection_from_da(day["target_pr"])
for start in range(0, plot_data.sizes["time"], 4):
    part = plot_data.isel(time=slice(start, start + 4))
    grid = part.plot(
        col="time",
        row="model",
        subplot_kws={"projection": projection},
        **STYLES["pr"],
    )
    for ax in grid.axs.flat:
        ax.coastlines()
    st.pyplot(grid.fig)
    plt.close(grid.fig)
