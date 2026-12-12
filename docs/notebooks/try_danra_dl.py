import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return


@app.cell
def _():
    from os.path import join
    import xarray as xr

    return (xr,)


@app.cell
def _(xr):
    fp = "https://object-store.os-api.cci1.ecmwf.int/mllam-testdata/danra_cropped/v0.2.0/height_levels.zarr"
    try:
        ds = xr.open_zarr(fp)
    except ValueError:
        ds = xr.open_dataset(fp)
    return (ds,)


@app.cell
def _(ds):
    ds.info()
    return


@app.cell
def _(ds):
    ds
    return


if __name__ == "__main__":
    app.run()
