#!/usr/bin/env python3

"""Plot the SST of the 500 year run.

Produces two figures:
1. A timeseries of the global mean annual SST (full run, first 100 years, last 100 years).
2. Maps of the annual mean and annual standard deviation of the SST for a selection of
   simulation years.
"""

import argparse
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

initial_ts_path = output_dir / "initial_ts_SST.zarr"
intermediate_ts_path = output_dir / "intermediate_ts_SST.zarr"
final_ts_path = output_dir / "final_ts_SST.zarr"
maps_path = output_dir / "annual_SST_stats.zarr"
cached_paths = [initial_ts_path, intermediate_ts_path, final_ts_path, maps_path]

input_files = [args.initial_file, args.intermediate_file, args.final_file]

if all(path.exists() for path in cached_paths):
    print(f"Loading cached data from {output_dir}")
    initial_ts = xr.open_dataarray(initial_ts_path)
    intermediate_ts = xr.open_dataarray(intermediate_ts_path)
    final_ts = xr.open_dataarray(final_ts_path)
    maps = xr.open_dataset(maps_path)

elif any(file is None for file in input_files):
    print(
        "Input files not specified and no cached data found. Looking for "
        "initial_ts_SST.zarr, intermediate_ts_SST.zarr, final_ts_SST.zarr and annual_SST_stats.zarr in:\n"
        f"{output_dir}"
        )
    exit(1)

else:
    try:
        initial_ds, intermediate_ds, final_ds = [
            xr.open_dataset(Path(file), consolidated=False) for file in input_files
        ]
    except FileNotFoundError:
        print("Invalid input files: \n\t" + "\n\t".join(input_files))
        exit(1)

    # Calculate timeseries
    initial_ts = transform_into_yearly_SST_ts(initial_ds)
    intermediate_ts = transform_into_yearly_SST_ts(intermediate_ds)
    final_ts = transform_into_yearly_SST_ts(final_ds)

    # Calculate maps
    maps = compute_annual_maps([initial_ds, intermediate_ds, final_ds], args.start_year)

    initial_ts.to_zarr(initial_ts_path, mode="w")
    intermediate_ts.to_zarr(intermediate_ts_path, mode="w")
    final_ts.to_zarr(final_ts_path, mode="w")
    # Keep track of the source files in the cache
    maps.attrs["source_files"] = "\n".join(str(file) for file in input_files)
    maps.to_zarr(maps_path, mode="w")

source_text = "Source files:\n" + maps.attrs.get("source_files", "unknown")


# Figure 1: Timeseries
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

fig.supxlabel(source_text, fontsize=8, style='italic')
fig.savefig(output_dir / "Mean_SST_timeseries.png")


# Figure 2: Annual mean and std. dev. maps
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

fig.supxlabel(source_text, fontsize=8, style='italic')
fig.savefig(output_dir / "Annual_SST_maps.png")
