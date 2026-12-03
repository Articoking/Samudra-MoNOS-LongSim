#!/usr/bin/env python3

"""Run a 5000 year inference with the 'thermo' version of Samudra."""

from pathlib import Path
import logging

import numpy as np

from monos.state import OceanState
from monos.forcing import Forcing
from monos.stepper import Stepper
from monos.writer import Writer
from monos.models.samudra_model import SamudraThermo, OM4Stats, om4_paths

# Config
initial_cond_path: Path = Path("../MoNOS/data/WOCE/samudra/woce_samudra_1975-12.zarr") # FILL IN
initial_cond_2_path: Path = Path("../MoNOS/data/WOCE/samudra/woce_samudra_1975-01.zarr") # FILL IN
forcing_path: Path = Path("../MoNOS/data/samudra/samudra_forcing_CORENYF.zarr") # FILL IN
samudra_seed_path: Path = Path("../MoNOS/data/samudra/model_weights/samudra_thermo_seed1.pt") # FILL IN
samudra_wetmask_path: Path = Path("../MoNOS/data/samudra/wetmasks/samudra_wetmask.zarr") # FILL IN
intermediate_output_path: Path = Path("/lustre/fsn1/projects/rech/rkm/urb11ak/outputs/5KY_samudra_intermediate.zarr") # FILL IN
final_output_path: Path = Path("/lustre/fsn1/projects/rech/rkm/urb11ak/outputs/5KY_samudra.zarr") # FILL IN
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
    output_path=intermediate_output_path,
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
n_years = 5000
n_total_steps = np.timedelta64(n_years * 365, "D") // (samudra.timestep * samudra.n_input_timesteps)
current_states = [initial_cond, initial_cond_2]
print("Stepping...")
for step_idx in range(n_total_steps):
    current_states = stepper.step(
        current_state=current_states,
        forcing=forcing
    )

    # Save a year every 25 years
    year = current_states[-1].time.astype("datetime64[Y]").astype(int) + 1970
    stepper.autosave = bool(year % 25 == 0)

    # Save the last 100 years always
    if step_idx >= (n_total_steps * 49 / 50):
        writer.output_path = final_output_path
        stepper.autosave = True

# Final save
print("Saving...")
writer.to_zarr()
print("Done!")
