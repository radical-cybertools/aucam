"""The recipe runner: one structure in, one label file out. Nothing here names a recipe.
From quacc: the recipe function it calls, and result["atoms"], ["results"], ["dir_name"].
From AuCaM: flow, reporter, context, and the "cpu_hours" it charges by.
Made up: the function names and the layout of the label file."""

import importlib
import json
import time
from pathlib import Path


def find_recipe(address):
    """Turn the text "quacc.recipes.vasp.aqcat.aqcat25_static_job" into the real function."""
    module, name = address.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def run_recipe(address, params, structure_file, label_file):
    """Run one recipe on one structure and save the label. Works without AuCaM too."""
    from ase.io import read
    from ase.io.jsonio import encode

    job = find_recipe(address)
    atoms = read(structure_file)          # atoms = which atoms, and where they sit
    result = job(atoms, **params)         # quacc writes VASP's input, runs VASP, reads the answer

    # All 11 recipes return the same kind of dictionary, so this part never changes.
    label = {
        "recipe": address,                # so labels from two recipes never get mixed up
        "params": params,
        "structure": Path(structure_file).stem,
        "atoms": result["atoms"],
        "energy": result["results"]["energy"],    # eV
        "forces": result["results"]["forces"],    # eV per angstrom, 3 numbers per atom
        "folder": str(result["dir_name"]),        # where the full VASP files are
    }

    # Write to a temporary name first, then rename: a crash can't leave half a label behind.
    label_file = Path(label_file)
    label_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = label_file.with_suffix(".tmp")
    tmp.write_text(encode(label))
    tmp.replace(label_file)
    return {"energy": float(label["energy"]), "n_atoms": len(label["forces"])}


async def label_one(flow, reporter, context):
    """The AuCaM workflow. AuCaM fills in these three arguments by name:
    flow = submits the work, reporter = sends news to AuCaM, context = this run's details."""
    name = {"structure": Path(context["structure_file"]).stem}

    # Say which structure this is before starting, so the controller knows it even if VASP fails.
    await reporter.emit(score=None, metrics=name)
    start = time.time()

    @flow.function_task                   # this decorator makes the function a task on the engine
    async def dft(address, params, structure_file, label_file):
        return run_recipe(address, params, structure_file, label_file)

    got = await dft(context["address"], context["params"],
                    context["structure_file"], context["label_file"])

    # Tell AuCaM what the run cost. This is a total for the run, not an extra amount.
    cpu_hours = (time.time() - start) / 3600 * context["resources"]["cpus"]
    await reporter.emit(score=got["energy"], metrics={**name, **got, "cpu_hours": cpu_hours})
