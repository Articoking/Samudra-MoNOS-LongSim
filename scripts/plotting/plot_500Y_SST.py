#!/usr/bin/env python3

"""Plot the SST of the 500 year run.

Produces three figures:
1. A timeseries of the global mean annual SST (full run, first 100 years, last 100 years).
2. Maps of the annual mean and annual standard deviation of the SST for a selection of
   simulation years.
3. Maps of the interannual standard deviation of the annual mean SST over the first and
   last ~100 years of the run.

Figures that already exist in the output directory are never overwritten: the script warns
the user and skips their calculation entirely.
"""

import argparse
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Simulation years (elapsed since the start of the run) to plot as maps.
# If the last one is not fully available, the last complete year of the run is used instead.
MAP_YEARS = [0, 100, 200, 300, 400, 500]
MIN_POINTS = 70


def get_sst(ds: xr.Dataset) -> xr.DataArray:
    """Extract the SST from an ocean trajectory."""
    return ds["thetao"].isel(depth=0)


def complete_years(ds: xr.Dataset, min_points: int = MIN_POINTS) -> np.ndarray:
    """Return the years of a trajectory that contain at least `min_points` timesteps."""
    points_per_year = ds["time"].groupby("time.year").count()
    return points_per_year.year.values[points_per_year.values >= min_points]


def transform_into_yearly_SST_ts(ds: xr.Dataset, min_points: int = MIN_POINTS) -> xr.DataArray:
    """Transform an ocean trajectory into a timeseries of mean annual SST.

    Parameters
    ----------
    ds : xr.Dataset
        The ocean trajectory
    min_points : int, optional
        Minimum number of timesteps a year must contain to be kept, by default 70.
        Years with fewer timesteps are dropped.

    Returns
    -------
    xr.DataArray
        The output timeseries
    """
    sst = get_sst(ds)

    # Area-weighted global mean at each timestep
    weights = np.cos(np.deg2rad(ds["lat"]))
    sst_global = sst.weighted(weights).mean(dim=("lat", "lon"))
    sst_yearly = sst_global.groupby("time.year").mean()

    # Drop years with too few timesteps
    sst_yearly = sst_yearly.sel(year=complete_years(ds, min_points))
    return sst_yearly


def compute_annual_maps(
    datasets: list[xr.Dataset],
    start_year: int,
    min_points: int = MIN_POINTS,
) -> xr.Dataset:
    """Compute maps of the annual mean and std. dev. of the SST for the years in MAP_YEARS.

    Parameters
    ----------
    datasets : list[xr.Dataset]
        The ocean trajectories, in chronological order.
    start_year : int
        Calendar year in which the simulation starts.
    min_points : int, optional
        Minimum number of timesteps a year must contain to be used, by default 70.

    Returns
    -------
    xr.Dataset
        Dataset with variables "mean" and "std", indexed by calendar "year".
    """
    available = {
        int(year): ds
        for ds in datasets
        for year in complete_years(ds, min_points)
    }
    last_year = max(available)

    maps = []
    for i, elapsed in enumerate(MAP_YEARS):
        year = start_year + elapsed
        if year not in available:
            if i == len(MAP_YEARS) - 1 and year > last_year:
                print(f"Year {year} is not complete, using last complete year {last_year} instead.")
                year = last_year
            else:
                raise ValueError(f"Year {year} is not available in the input files.")

        ds = available[year]
        sst = get_sst(ds).sel(time=ds["time"].dt.year == year)
        maps.append(
            xr.Dataset({
                "mean": sst.mean(dim="time"),
                "std": sst.std(dim="time"),
            }).expand_dims(year=[year])
        )

    return xr.concat(maps, dim="year")


def compute_interannual_std(ds: xr.Dataset, min_points: int = MIN_POINTS) -> xr.DataArray:
    """Compute the interannual std. dev. of the annual mean SST map of a trajectory.

    The trajectory is cropped to its years containing at least `min_points` timesteps, the
    SST is averaged in time over each of those years (no spatial mean), and the std. dev. of
    the resulting annual mean maps is computed along the year dimension.

    Parameters
    ----------
    ds : xr.Dataset
        The ocean trajectory
    min_points : int, optional
        Minimum number of timesteps a year must contain to be used, by default 70.

    Returns
    -------
    xr.DataArray
        2D map of the interannual std. dev., with the first and last calendar years used
        stored in the scalar coordinates "first_year" and "last_year".
    """
    years = complete_years(ds, min_points)
    sst = get_sst(ds)
    sst = sst.sel(time=ds["time"].dt.year.isin(years))
    annual_means = sst.groupby("time.year").mean(dim="time")
    return annual_means.std(dim="year").assign_coords(
        first_year=int(years.min()),
        last_year=int(years.max()),
    )


def sign_figure(fig: plt.Figure, source_text: str) -> None:
    """Add the source files and the creation datetime at the bottom of a figure.

    The datetime goes in the bottom right corner, level with the last line of the source
    files. If a long file path would overlap it, an empty line is added below the source
    files to make room for it.
    """
    label = fig.supxlabel(source_text, fontsize=8, style="italic")
    stamp = fig.text(
        0.995, 0.005,
        f"{datetime.now():%Y-%m-%d %H:%M}",
        ha="right", va="bottom",
        fontsize=8, style="italic",
    )
    fig.canvas.draw()  # Run the layout engine to get the final text positions
    if label.get_window_extent().overlaps(stamp.get_window_extent()):
        label.set_text(source_text + "\n")


def figure_exists(path: Path) -> bool:
    """Warn the user and return True if a figure already exists at `path`."""
    if path.exists():
        print(f"WARNING: {path} already exists. Skipping this figure, the old one is left intact.")
        return True
    return False


def cached_source_text(*caches: xr.Dataset | xr.DataArray) -> str:
    """Build the source files text from the attributes of cached data."""
    for data in caches:
        if "source_files" in data.attrs:
            return "Source files:\n" + data.attrs["source_files"]
    return "Source files:\nunknown"


parser = argparse.ArgumentParser(
            prog='500Y SST Plotter',
            description="Plot the SST of the 500 year run.",
            )

parser.add_argument("-n", "--initial_file", default=None)
parser.add_argument("-i", "--intermediate_file", default=None)
parser.add_argument("-f", "--final_file", default=None)
parser.add_argument("-o", "--output_dir", default=None)
parser.add_argument(
    "-s", "--start_year", type=int, default=1975,
    help="Calendar year of the initial condition, used to convert calendar years into "
    "simulation years (default: 1975).",
)

args = parser.parse_args()

try:
    output_dir = Path(args.output_dir)
except TypeError:
    output_dir = Path(__file__).parent
    print(f"Invalid output path, saving to {output_dir} instead.")

# Figures
timeseries_fig_path = output_dir / "Mean_SST_timeseries.png"
maps_fig_path = output_dir / "Annual_SST_maps.png"
interannual_fig_path = output_dir / "Interannual_SST_std_maps.png"

# Cached intermediate results
initial_ts_path = output_dir / "initial_ts_SST.zarr"
intermediate_ts_path = output_dir / "intermediate_ts_SST.zarr"
final_ts_path = output_dir / "final_ts_SST.zarr"
maps_path = output_dir / "annual_SST_stats.zarr"
interannual_path = output_dir / "interannual_SST_std.zarr"

input_files = [args.initial_file, args.intermediate_file, args.final_file]
input_source_text = "\n".join(str(file) for file in input_files)


@cache
def open_input_datasets() -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Open the input trajectories. Only called when some cached data is missing."""
    if any(file is None for file in input_files):
        print(
            "Input files not specified and cached data missing. Specify the input files or "
            f"place the cached data in:\n{output_dir}"
        )
        exit(1)
    try:
        return tuple(xr.open_dataset(Path(file), consolidated=False) for file in input_files)
    except FileNotFoundError:
        print("Invalid input files: \n\t" + "\n\t".join(input_files))
        exit(1)


# Figure 1: Timeseries
if not figure_exists(timeseries_fig_path):
    ts_paths = [initial_ts_path, intermediate_ts_path, final_ts_path]
    if all(path.exists() for path in ts_paths):
        print(f"Loading cached timeseries from {output_dir}")
        initial_ts, intermediate_ts, final_ts = [xr.open_dataarray(path) for path in ts_paths]
        # Older caches only stored the source files in the annual maps cache
        fallback = [xr.open_dataset(maps_path)] if maps_path.exists() else []
        source_text = cached_source_text(initial_ts, *fallback)
    else:
        initial_ts, intermediate_ts, final_ts = [
            transform_into_yearly_SST_ts(ds) for ds in open_input_datasets()
        ]
        for ts, path in zip([initial_ts, intermediate_ts, final_ts], ts_paths):
            # Keep track of the source files in the cache
            ts.attrs["source_files"] = input_source_text
            ts.to_zarr(path, mode="w")
        source_text = "Source files:\n" + input_source_text

    fig, axs = plt.subplots(3, 1, figsize=(12, 12), layout="constrained")

    # Simulation years elapsed since the start of the run
    initial_sim_years = initial_ts.year - args.start_year
    intermediate_sim_years = intermediate_ts.year - args.start_year
    final_sim_years = final_ts.year - args.start_year

    axs[0].plot(initial_sim_years, initial_ts, color="tab:blue")
    axs[0].plot(intermediate_sim_years, intermediate_ts, marker="o", linewidth=0, color="tab:blue")
    axs[0].plot(final_sim_years, final_ts, color="tab:blue")
    axs[0].set_title("Full simulation")

    axs[1].plot(initial_sim_years, initial_ts, color="tab:blue")
    axs[1].set_title(f"First {len(initial_ts.year)} years")

    axs[2].plot(final_sim_years, final_ts, color="tab:blue")
    axs[2].set_title(f"Last {len(final_ts.year)} years")

    for ax in axs:
        ax.grid()
        ax.set_xlabel("Simulation year")
        ax.set_ylabel("Mean SST (°C)")

    sign_figure(fig, source_text)
    fig.savefig(timeseries_fig_path)
    plt.close(fig)


# Figure 2: Annual mean and std. dev. maps
if not figure_exists(maps_fig_path):
    if maps_path.exists():
        print(f"Loading cached annual maps from {output_dir}")
        maps = xr.open_dataset(maps_path)
        source_text = cached_source_text(maps)
    else:
        maps = compute_annual_maps(list(open_input_datasets()), args.start_year)
        # Keep track of the source files in the cache
        maps.attrs["source_files"] = input_source_text
        maps.to_zarr(maps_path, mode="w")
        source_text = "Source files:\n" + input_source_text

    n_rows = len(maps.year)
    # Match the figure height to the maps' aspect ratio to avoid empty space
    map_aspect = float(np.ptp(maps.lat.values) / np.ptp(maps.lon.values))
    map_width = 5.4  # Approximate width of each map in inches
    fig, axs = plt.subplots(
        n_rows, 2,
        figsize=(12, n_rows * (map_width * map_aspect + 0.2) + 1.7),
        sharex=True, sharey=True,
        layout="compressed",
    )
    fig.get_layout_engine().set(
        rect=(0, 0, 1, 0.98),  # Extra top margin
        h_pad=0.1, w_pad=0.1,  # Space between maps, in inches
    )

    mean_kwargs = dict(
        cmap="RdYlBu_r",
        vmin=float(maps["mean"].min()),
        vmax=float(maps["mean"].max()),
    )
    std_kwargs = dict(
        cmap="viridis",
        vmin=0,
        vmax=float(maps["std"].max()),
    )

    for row, year in enumerate(maps.year.values):
        year_maps = maps.sel(year=year)
        mean_im = axs[row, 0].pcolormesh(maps.lon, maps.lat, year_maps["mean"], **mean_kwargs)
        std_im = axs[row, 1].pcolormesh(maps.lon, maps.lat, year_maps["std"], **std_kwargs)

        axs[row, 0].set_ylabel(f"Year {int(year) - args.start_year}", fontsize=21)

    for ax in axs.flat:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    axs[0, 0].set_title("Annual mean", fontsize=21)
    axs[0, 1].set_title("Annual std. dev.", fontsize=21)

    fig.colorbar(mean_im, ax=axs[:, 0], location="bottom", label="SST (°C)", shrink=0.8, pad=0.02)
    fig.colorbar(std_im, ax=axs[:, 1], location="bottom", label="SST std. dev. (°C)", shrink=0.8, pad=0.02)

    sign_figure(fig, source_text)
    fig.savefig(maps_fig_path)
    plt.close(fig)


# Figure 3: Interannual std. dev. maps over the first and last ~100 years
if not figure_exists(interannual_fig_path):
    if interannual_path.exists():
        print(f"Loading cached interannual std. dev. maps from {output_dir}")
        interannual = xr.open_dataarray(interannual_path)
        source_text = cached_source_text(interannual)
    else:
        initial_ds, _, final_ds = open_input_datasets()
        interannual = xr.concat(
            [compute_interannual_std(initial_ds), compute_interannual_std(final_ds)],
            dim="period",
        ).assign_coords(period=["first", "last"])
        # Keep track of the source files in the cache
        interannual.attrs["source_files"] = input_source_text
        interannual.to_zarr(interannual_path, mode="w")
        source_text = "Source files:\n" + input_source_text

    n_rows = len(interannual.period)
    # Match the figure height to the maps' aspect ratio to avoid empty space
    map_aspect = float(np.ptp(interannual.lat.values) / np.ptp(interannual.lon.values))
    map_width = 7.0  # Approximate width of each map in inches
    fig, axs = plt.subplots(
        n_rows, 1,
        figsize=(8, n_rows * (map_width * map_aspect + 0.2) + 2.2),
        sharex=True, sharey=True,
        layout="compressed",
    )
    fig.get_layout_engine().set(
        rect=(0, 0, 1, 0.99),  # Extra top margin
        h_pad=0.04, w_pad=0.04, hspace=0.02,  # Padding around the maps, in inches
    )

    std_kwargs = dict(
        cmap="viridis",
        vmin=0,
        vmax=float(interannual.max()),
    )

    for ax, period in zip(axs, interannual.period.values):
        period_map = interannual.sel(period=period)
        im = ax.pcolormesh(interannual.lon, interannual.lat, period_map, **std_kwargs)

        first = int(period_map["first_year"]) - args.start_year
        last = int(period_map["last_year"]) - args.start_year
        ax.set_ylabel(f"Years {first}-{last}", fontsize=21)

        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("interannual SST std. dev", fontsize=21)
    fig.colorbar(im, ax=axs, location="bottom", label="SST std. dev. (°C)", shrink=0.8, pad=0.02)

    sign_figure(fig, source_text)
    fig.savefig(interannual_fig_path)
    plt.close(fig)
