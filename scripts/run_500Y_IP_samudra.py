#!/usr/bin/env python3

"""
Run a 500 year inference with the 'thermo' version of Samudra.

This script starts the simulation in the boreal summer instead of its winter, so we
name it an Inverted Phase (IP) simulation.
"""

from pathlib import Path
import logging

import numpy as np

from monos.state import OceanState
from monos.forcing import Forcing
from monos.stepper import Stepper
from monos.writer import Writer
from monos.models.samudra_model import SamudraThermo, OM4Stats, om4_paths

# Config
initial_cond_path: Path = Path("../MoNOS/data/WOCE/samudra/woce_samudra_1975-06.zarr") # FILL IN
initial_cond_2_path: Path = Path("../MoNOS/data/WOCE/samudra/woce_samudra_1975-07.zarr") # FILL IN
forcing_path: Path = Path("../MoNOS/data/samudra/samudra_forcing_CORENYF.zarr") # FILL IN
samudra_seed_path: Path = Path("../MoNOS/data/samudra/model_weights/samudra_thermo_seed1.pt") # FILL IN
samudra_wetmask_path: Path = Path("../MoNOS/data/samudra/wetmasks/samudra_wetmask.zarr") # FILL IN
initial_output_path: Path = Path("/lustre/fsn1/projects/rech/rkm/urb11ak/outputs/500Y_IP_samudra/500Y_IP_samudra_initial.zarr") # FILL IN
intermediate_output_path: Path = Path("/lustre/fsn1/projects/rech/rkm/urb11ak/outputs/500Y_IP_samudra/500Y_IP_samudra_intermediate.zarr") # FILL IN
final_output_path: Path = Path("/lustre/fsn1/projects/rech/rkm/urb11ak/outputs/500Y_IP_samudra/500Y_IP_samudra_final.zarr") # FILL IN
logfile_path = final_output_path.with_suffix(".log")
logging.basicConfig(filename=logfile_path, encoding='utf-8', level=logging.INFO)

# Load OceanState
print("Loading ICS")
initial_cond = OceanState.from_zarr(initial_cond_path)
initial_cond_2 = OceanState.from_zarr(initial_cond_2_path)

# Load Forcing
print("Loading forcing")
forcing = Forcing.from_zarr(forcing_path, repeating=True)

# Load ModelStats
print("Loading OM4 stats")
om4_means_path, om4_stds_path, _ = om4_paths()
stats = OM4Stats(
    means_path=om4_means_path,
    stds_path=om4_stds_path,
)

# Init SamudraThermo
print("Instantiating SamudraThermo")
samudra = SamudraThermo(
    seed_path=samudra_seed_path,
    stats=stats,
    wetmask_path=samudra_wetmask_path,
)
print("Loading model weights")
samudra.load_model()

# Init Writer
print("Initializing Writer")
writer = Writer(
    output_path=initial_output_path,
    input_format="samudra",
    output_format="fixed_depth",
)

# Init Stepper
print("Initializing Stepper")
stepper = Stepper(
        model=samudra,
        writer=writer,
        autosave=True
    )

# Simulation loop
n_years = 500
n_total_steps = np.timedelta64(n_years * 365, "D") // (samudra.timestep * samudra.n_input_timesteps)
current_states = [initial_cond, initial_cond_2]
start_year = current_states[-1].time.astype("datetime64[Y]").astype(int) + 1970
final_year = start_year + n_years
step_dt = samudra.timestep * samudra.n_input_timesteps


def save_policy(year: int) -> tuple[Path, bool]:
    """Return (output path, autosave) for a state in the given year."""
    if year < start_year + 100:
        # Save the first 100 years always
        return initial_output_path, True
    if year >= final_year - 100:
        # Save the last 100 years always
        return final_output_path, True
    # Save a year every 25 years
    return intermediate_output_path, bool(year % 25 == 0)


print("Stepping...")
for step_idx in range(n_total_steps):
    # Decide where the state produced by this step goes *before* stepping
    next_time = current_states[-1].time + step_dt
    next_year = next_time.astype("datetime64[Y]").astype(int) + 1970
    output_path, autosave = save_policy(next_year)

    if output_path != writer.output_path:
        # Flush everything buffered for the old file before switching
        writer.to_zarr()
        stepper.unsaved_steps = 0
        writer.output_path = output_path
    stepper.autosave = autosave

    current_states = stepper.step(
        current_state=current_states,
        forcing=forcing
    )

# Final save
print("Saving...")
writer.to_zarr()
print("Done!")
