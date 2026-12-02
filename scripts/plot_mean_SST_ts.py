#!/usr/bin/env python3

"""Plot a timeseries of the mean SST."""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
            prog='Mean SST Plotter',
            description="Plot a timeseries of the mean SST.",
            )

parser.add_argument("-f", "--input_file", required=True)
parser.add_argument("-i", "--intermediate_file", required=True)
parser.add_argument("-o", "--output_dir", default=None)

args = parser.parse_args()

input_path = Path(args.input_file)
intermediate_path = Path(args.intermediate_file)

try:
    output_dir = Path(args.output_dir)
except TypeError:
    output_dir = Path(__file__).parent
    print(f"Invalid output path, saving to {output_dir} instead.")

try:
    final_ds = xr.open_dataset(
        input_path,
        consolidated=False,
        )
    intermediate_ds = xr.open_dataset(
        intermediate_path,
        consolidated=False,
        )
except FileNotFoundError:
    print(f"Invalid input file: {args.input_file}")
    exit(1)

def transform_into_yearly_SST_ts(ds: xr.Dataset) -> xr.DataArray:
    """Transform an ocean trajectory into a timeseries of mean annual SST.

    Parameters
    ----------
    ds : xr.Dataset
        The ocean trajectory

    Returns
    -------
    xr.DataArray
        The output timeseries
    """
    sst :xr.DataArray = ds["thetao"].isel(depth=0)

    # Area-weighted global mean at each timestep
    weights = np.cos(np.deg2rad(ds["lat"]))
    sst_global = sst.weighted(weights).mean(dim=("lat", "lon"))
    sst_yearly = sst_global.groupby("time.year").mean()
    return sst_yearly


# Calculate timeseries
final_ts = transform_into_yearly_SST_ts(final_ds)
intermediate_ts = transform_into_yearly_SST_ts(intermediate_ds)

final_ts.to_zarr(output_dir / "final_ts.zarr")
intermediate_ts.to_zarr(output_dir / "intermediate_ts.zarr")


# Plotting
fig, axs = plt.subplots(2, 1, figsize=(12,6))

axs[0].plot(intermediate_ts, marker="o", linewidth=0, color="tab:blue")
axs[0].plot(final_ts, color="tab:blue")
axs[0].set_title("Full simulation")

axs[1].plot(final_ts, color="tab:blue")
axs[1].set_title(f"Last {len(final_ts.year)} years")

for ax in axs:
    ax.grid()
    ax.set_xlabel("Year")
    ax.set_xylabel("Mean SST (°C)")

fig.text(
    0.5, 0.01,  # x, y position (0.5 is center, 0.01 is near the bottom)
    f"Source files: {args.input_path}, {args.intermediate_path}",
    ha='center',  # Horizontal alignment
    fontsize=8,
    style='italic'
)

fig.savefig(output_dir / "Mean_SST_timeseries.png")