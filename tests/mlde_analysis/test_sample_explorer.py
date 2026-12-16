from pathlib import Path

import numpy as np
import pytest
import streamlit as st
import xarray as xr
from streamlit.testing.v1 import AppTest

from mlde_analysis import sample_explorer


@pytest.fixture
def samples():
    time = xr.date_range(
        "2001-02-30", periods=6, freq="h", calendar="360_day", use_cftime=True
    ).append(
        xr.date_range(
            "2001-03-01", periods=6, freq="h", calendar="360_day", use_cftime=True
        )
    )
    target = np.broadcast_to(np.arange(12)[None, :, None, None], (2, 12, 2, 2))
    target = target + np.arange(2)[:, None, None, None] * 2
    pred = np.broadcast_to(target[None, None, ...], (2, 2, 2, 12, 2, 2)) + 10
    pred = pred + np.arange(2)[:, None, None, None, None, None] * 100
    pred = pred + np.arange(2)[None, :, None, None, None, None] * 20
    pred = pred + np.arange(2)[None, None, :, None, None, None] * 5
    return xr.Dataset(
        {
            "target_pr": (
                ("ensemble_member", "time", "lat", "lon"),
                target,
                {"grid_mapping": "latitude_longitude"},
            ),
            "pred_pr": (
                ("model", "sample_id", "ensemble_member", "time", "lat", "lon"),
                pred,
                {"grid_mapping": "latitude_longitude"},
            ),
        },
        coords={
            "model": ["first", "second"],
            "sample_id": [4, 8],
            "ensemble_member": ["one", "two"],
            "time": time,
            "lat": [50, 51],
            "lon": [-2, -1],
        },
    )


def test_params_override_defaults(tmp_path):
    path = tmp_path / "params.yml"
    path.write_text("split: test\nsamples_per_run: 2\n")
    params = sample_explorer.load_params(path)
    assert params["split"] == "test"
    assert params["samples_per_run"] == 2
    assert params["dataset_configs"] == sample_explorer.load_params()["dataset_configs"]

    path.write_text("- not a mapping\n")
    with pytest.raises(ValueError, match="Expected a mapping"):
        sample_explorer.load_params(path)


@pytest.mark.parametrize(
    "hours, expected", [(1, [0, 1, 2, 3, 4, 5]), (3, [1, 4]), (6, [2.5])]
)
def test_select_day_and_means(samples, hours, expected):
    assert sample_explorer.available_dates(samples) == ["2001-02-30", "2001-03-01"]
    day = sample_explorer.select_day(samples, "2001-02-30", "two", 1, ["second"])
    result = sample_explorer.precipitation_means(day, hours, "CPM")
    assert result.model.values.tolist() == ["Simulation (CPM)", "second"]
    np.testing.assert_allclose(
        result.sel(model="Simulation (CPM)")[:, 0, 0], np.array(expected) + 2
    )
    np.testing.assert_allclose(
        result.sel(model="second")[:, 0, 0], np.array(expected) + 137
    )


def test_empty_selection_fails(samples):
    with pytest.raises(ValueError, match="No data available"):
        sample_explorer.select_day(samples, "2001-02-29", "one", 0, ["first"])
    with pytest.raises(ValueError, match="Select at least one model"):
        sample_explorer.select_day(samples, "2001-02-30", "one", 0, [])


def require_dask_worker(block):
    from dask.distributed import get_worker

    get_worker()
    return block


def test_streamlit_app_selectors(samples, monkeypatch, request):
    from cartopy.mpl.geoaxes import GeoAxes
    from dask.distributed import get_client

    calls = []
    clients = []
    samples = samples.chunk({"time": 3})
    for name in samples.data_vars:
        samples[name].data = samples[name].data.map_blocks(
            require_dask_worker, dtype=samples[name].dtype
        )

    def cleanup():
        for client in clients:
            client.close()
        st.cache_resource.clear()

    request.addfinalizer(cleanup)

    def fake_load(params):
        client = get_client()
        assert client.status == "running"
        clients.append(client)
        calls.append(params)
        return {"CPM": samples}

    monkeypatch.setattr(sample_explorer, "load_eval_data", fake_load)
    monkeypatch.setattr(GeoAxes, "coastlines", lambda self: None)
    path = Path(__file__).resolve().parents[2] / "apps/samples.py"
    app = AppTest.from_file(str(path), default_timeout=60).run()
    assert not app.exception
    assert app.selectbox[1].value == "CPM"
    assert app.selectbox[4].options == ["2001-02-30", "2001-03-01"]
    assert app.selectbox[3].options == ["4", "8"]

    app.selectbox[4].select("2001-03-01")
    app.selectbox[5].select(6)
    app.multiselect[0].select("second").unselect("first")
    app.run()
    assert not app.exception
    assert app.subheader[0].value == "2001-03-01: 6-hour mean precipitation"
    assert len(calls) == 1

    app.selectbox[0].select("cpmlatte-5km-uk-small").run()
    assert not app.exception
    assert len(calls) == 2
    assert clients[0] is clients[1]
    assert clients[0].cluster.scheduler.http_server.address == "127.0.0.1"
    assert set(
        clients[0].run(lambda dask_worker: dask_worker.http_server.address).values()
    ) == {"127.0.0.1"}
    assert calls[-1]["dataset_configs"]["CPM"] == "uk_ccpm-5km_small_1hr_pr"
