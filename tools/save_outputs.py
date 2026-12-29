#!/usr/bin/env python3
"""Run a finished solution with the real room models and save its outputs in place.

A committed `solution.ipynb` keeps its outputs so it can be read without a GPU (CLAUDE.md).
Those outputs are only worth reading if they come from the models participants use, not from
the scaled-down CI stand-ins, so this runs with `FAST_CI` unset.

    uv run python tools/save_outputs.py src/day3-weights/distillation/solution.ipynb

Run it where the lab is meant to run: on a GPU for the labs that ask for one. Without a GPU the
0.5B-1.5B labs still finish in minutes; the header of each lab says what it needs.

Prints how long each slow cell took, to check against the runtimes a lab states.

Only stdout, results and figures are kept. stderr is dropped: download progress bars and
library warnings are noise in a notebook someone reads on GitHub.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from run_notebooks import _kernel_for_this_interpreter, _rel

SLOW_CELL_SECONDS = 5


def _report_timings(cells: list) -> None:
    """Print every cell slower than SLOW_CELL_SECONDS: what a participant waits on per re-run."""
    total = 0.0
    for cell in cells:
        timing = cell.get("metadata", {}).get("execution", {})
        start, end = timing.get("iopub.execute_input"), timing.get("shell.execute_reply")
        if not (start and end):
            continue
        seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        total += seconds
        if seconds >= SLOW_CELL_SECONDS:
            first_line = next((ln for ln in cell.source.splitlines() if ln.strip()), "")
            print(f"  {seconds:6.0f}s  {first_line[:90]}")
    print(f"  {total:6.0f}s  total")


def save(path: Path) -> None:
    nb = nbformat.read(path, as_version=4)
    # Execute a copy without the install cells (the package is already installed from the
    # working tree), then carry the outputs back by cell id so nothing else in the file moves.
    run = nbformat.from_dict(nb)
    run.cells = [c for c in run.cells if not (c.cell_type == "code" and "pip install" in c.source)]
    km = _kernel_for_this_interpreter()
    try:
        NotebookClient(run, km=km, timeout=3600).execute(cwd=str(path.parent))
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)

    _report_timings(run.cells)
    outputs = {c.id: c.outputs for c in run.cells if c.cell_type == "code"}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for output in outputs.get(cell.id, []):
            if output.output_type == "stream" and output.name == "stderr":
                continue
            if "application/vnd.jupyter.widget-view+json" in output.get("data", {}):
                continue  # progress-bar widgets render as nothing without their saved state
            if "execution_count" in output:
                output["execution_count"] = None
            kept.append(output)
        cell.outputs = kept
    nbformat.write(nb, path)
    print(f"saved  {_rel(path)}")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    os.environ.pop("FAST_CI", None)
    for arg in sys.argv[1:]:
        path = Path(arg).resolve()
        if path.name == "lab.ipynb":
            print(f"skip   {arg}: a participant notebook ships without outputs")
            continue
        save(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
