"""
test_assignment.py
------------------
Benchmark an external solver's task assignment against the formal metric
defined in metric.py, and optionally compare it against the MILP optimum.

Inputs
------
1. A scenario JSON file produced by generate_scenario.py.
2. A task assignment CSV file in *dense-matrix* format:

     CSV layout
     ~~~~~~~~~~
     Row i   → rover with rover_id = i  (0-indexed, ordered by rover_id)
     Col j   → task  with  task_id  = j  (0-indexed, ordered by task_id)
     Cell    → sequence position (1-based integer) if rover i is assigned
               task j, 0 or blank otherwise.

     Example (3 rovers, 4 tasks):
       0,1,0,2
       2,0,1,0
       0,0,0,0

     Rover 0: task 1 first, task 3 second
     Rover 1: task 2 first, task 0 second
     Rover 2: no tasks

     The CSV must have exactly num_rovers rows and num_tasks columns.
     A header row is optional; if present it is skipped automatically.

Start times
-----------
Start times are *recomputed* from the ordered sequence using
metric.compute_start_times() (direct travel, no waiting between tasks).
This matches the timing model used by MetricEngine and the MILP solver.
If the external solver's internal timing differs (e.g. it inserts waits
for communication windows), those differences will be visible in the
lateness term; the start-time recomputation is the ground-truth baseline.

Outputs
-------
* Metric breakdown printed to stdout (always).
* Feasibility violations printed to stdout (always).
* Optional comparison against MILP optimum (--compare-milp).
* Optional assignment plot saved as PNG (--plot / --plot-out).

Usage
-----
  python test_assignment.py <scenario.json> <assignment.csv> [options]

  Options
  -------
  --solver-name STR     Label for the external solver in the report
                        [default: "External"]
  --compare-milp        Run the MILP B&B solver and print a side-by-side
                        comparison table.  Adds solve time.
  --milp-time-limit F   Time limit for the MILP solver [s]  [default: 120]
  --plot                Save an assignment map PNG alongside the CSV.
  --plot-out PATH       Path for the plot PNG  [default: <csv_stem>_plot.png]
  --quiet               Print only the final Φ score.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from models import Rover, Task, Scenario
from metric import (
    Assignment,
    MetricEngine,
    compute_start_times,
    build_assignment_from_routes,
)
from generate_scenario import load_scenario_json


# ---------------------------------------------------------------------------
# CSV parser
# ---------------------------------------------------------------------------

def load_assignment_csv(
    csv_path:  str | Path,
    scenario:  Scenario,
) -> Assignment:
    """
    Parse a dense-matrix assignment CSV and return a fully populated
    Assignment with start times recomputed from the ordered routes.

    Parameters
    ----------
    csv_path : path to the CSV file.
    scenario : the Scenario the assignment was produced for.

    Returns
    -------
    Assignment

    Raises
    ------
    ValueError
        If the CSV dimensions do not match the scenario, or if a task
        appears more than once across all rover routes.
    """
    path = Path(csv_path)
    raw  = path.read_text(encoding="utf-8").strip().splitlines()

    M = scenario.num_rovers
    N = scenario.num_tasks

    # Strip optional header: skip first row if it cannot be parsed as ints
    rows = []
    for line_no, line in enumerate(raw):
        cells = [c.strip() for c in line.split(",")]
        try:
            rows.append([int(c) if c else 0 for c in cells])
        except ValueError:
            if line_no == 0:
                continue   # header row — skip
            raise ValueError(
                f"CSV parse error on line {line_no + 1}: '{line}'"
            )

    # Validate dimensions
    if len(rows) != M:
        raise ValueError(
            f"CSV has {len(rows)} rows but scenario has {M} rovers."
        )
    for i, row in enumerate(rows):
        if len(row) != N:
            raise ValueError(
                f"CSV row {i} has {len(row)} columns but scenario has {N} tasks."
            )

    # Build ordered routes from the sequence positions
    # routes[rover_id] = list of task_ids in execution order
    routes: Dict[int, List[int]] = {}
    rover_ids = [r.rover_id for r in scenario.rovers]

    for i, rover_id in enumerate(rover_ids):
        row = rows[i]
        # Collect (seq_pos, task_id) pairs where seq_pos > 0
        assigned = [
            (seq, j)
            for j, seq in enumerate(row)
            if seq > 0
        ]
        # Sort by sequence position to recover visit order
        assigned.sort(key=lambda x: x[0])
        routes[rover_id] = [scenario.tasks[j].task_id for _, j in assigned]

    # Guard: no task assigned to more than one rover
    all_assigned: List[int] = []
    for tid_list in routes.values():
        all_assigned.extend(tid_list)
    if len(all_assigned) != len(set(all_assigned)):
        seen: Dict[int, int] = {}
        duplicates = []
        for rover_id, tid_list in routes.items():
            for tid in tid_list:
                if tid in seen:
                    duplicates.append(
                        f"Task {tid} assigned to Rover {seen[tid]} and Rover {rover_id}"
                    )
                else:
                    seen[tid] = rover_id
        raise ValueError(
            "Duplicate task assignments in CSV:\n" + "\n".join(duplicates)
        )

    # Recompute start times using direct-travel timing model
    task_map  = {t.task_id: t for t in scenario.tasks}
    rover_map = {r.rover_id: r for r in scenario.rovers}

    all_start_times: Dict[Tuple[int, int], float] = {}
    for rover_id, task_ids in routes.items():
        rover = rover_map[rover_id]
        st = compute_start_times(rover, task_ids, task_map)
        all_start_times.update(st)

    return Assignment(
        assignment   = routes,
        start_times  = all_start_times,
        solver_name  = "External",   # overwritten by caller
        solve_time_s = 0.0,
    )


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------

_SEP  = "=" * 60
_SEP2 = "-" * 60


def _print_assignment_detail(
    scenario: Scenario,
    asgn:     Assignment,
    metric:   MetricEngine,
) -> None:
    """Print per-rover route detail to stdout."""
    task_map  = {t.task_id: t for t in scenario.tasks}
    wl        = metric.workload_vector(asgn)

    print(f"\n{_SEP2}")
    print("  Route detail")
    print(_SEP2)

    for rover in scenario.rovers:
        rid      = rover.rover_id
        task_ids = asgn.tasks_for_rover(rid)
        tools_on = [k for k, v in enumerate(rover.toolset) if v]
        print(f"\n  {rover.name}  tools={tools_on}  "
              f"batt={rover.battery_initial:.0f}/{rover.battery_capacity:.0f} Wh  "
              f"workload={wl[rid]/3600:.2f}h")

        if not task_ids:
            print("    (no tasks assigned)")
            continue

        for seq, tid in enumerate(task_ids, 1):
            task = task_map[tid]
            t0   = asgn.start_times.get((rid, tid), 0.0)
            t1   = t0 + task.time_to_execute
            late = task.lateness(t1)
            dl   = f"{task.deadline/3600:.2f}h" if task.deadline is not None else "—"
            flag = "  ⚠ LATE" if late > 0 else ""
            print(
                f"    [{seq}] {task.name:<12s}  tool={task.required_tool}  "
                f"val={task.science_value:.2f}×{task.priority:.1f}  "
                f"start={t0/3600:.2f}h  finish={t1/3600:.2f}h  "
                f"dl={dl}  late={late/3600:.3f}h{flag}"
            )


def _print_comparison_table(
    ext_bd:   Dict,
    milp_bd:  Dict,
    ext_name: str,
    milp_solve_time: float,
) -> None:
    """Side-by-side comparison of external solver vs MILP optimum."""
    col_w = 20
    name_w = 28

    def row(label: str, ext_val, milp_val, fmt: str = ".4f") -> str:
        ev = format(ext_val,  fmt) if isinstance(ext_val,  float) else str(ext_val)
        mv = format(milp_val, fmt) if isinstance(milp_val, float) else str(milp_val)
        return f"  {label:<{name_w}}  {ev:>{col_w}}  {mv:>{col_w}}"

    print(f"\n{_SEP}")
    print(f"  Comparison: {ext_name} vs MILP optimum")
    print(_SEP)
    header = f"  {'Metric':<{name_w}}  {ext_name:>{col_w}}  {'MILP-BnB':>{col_w}}"
    print(header)
    print(f"  {'-'*name_w}  {'-'*col_w}  {'-'*col_w}")
    print(row("Tasks assigned",
              f"{ext_bd['tasks_assigned']}/{ext_bd['tasks_total']}",
              f"{milp_bd['tasks_assigned']}/{milp_bd['tasks_total']}", fmt="s"))
    print(row("Science (norm)",     ext_bd["science_norm"],     milp_bd["science_norm"]))
    print(row("Lateness (norm)",    ext_bd["lateness_norm"],    milp_bd["lateness_norm"]))
    print(row("Max workload (norm)",ext_bd["workload_norm"],    milp_bd["workload_norm"]))
    print(f"  {'-'*name_w}  {'-'*col_w}  {'-'*col_w}")
    print(row("Φ (objective)",      ext_bd["phi"],              milp_bd["phi"]))
    print(f"  {'-'*name_w}  {'-'*col_w}  {'-'*col_w}")

    # Optimality gap  (MILP Φ may be slightly above the LP relaxation
    # upper bound due to B&B; treat it as the reference optimum)
    milp_phi = milp_bd["phi"]
    ext_phi  = ext_bd["phi"]
    if abs(milp_phi) > 1e-9:
        gap_pct = 100.0 * (milp_phi - ext_phi) / abs(milp_phi)
        gap_str = f"{gap_pct:+.2f} %"
    else:
        gap_str = "N/A"
    print(f"  {'Optimality gap':<{name_w}}  {gap_str:>{col_w}}  {'(reference)':>{col_w}}")
    print(f"  {'MILP solve time':<{name_w}}  {'':>{col_w}}  {milp_solve_time:>{col_w}.2f}s")
    print(_SEP)


# ---------------------------------------------------------------------------
# Optional plot  (reuses simulate.py's plot_assignment)
# ---------------------------------------------------------------------------

def _save_plot(
    scenario:  Scenario,
    asgn:      Assignment,
    metric:    MetricEngine,
    plot_path: Path,
    solver_name: str,
) -> None:
    """Save an assignment map PNG. Imports simulate lazily to keep the script
    lightweight when --plot is not requested."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        from simulate import plot_assignment
    except ImportError as exc:
        print(f"  ⚠  Cannot generate plot — {exc}", file=sys.stderr)
        return

    # Temporarily patch the solver name into meta so the plot title is right
    orig_name = asgn.solver_name
    asgn.solver_name = solver_name
    asgn.meta.setdefault("status", "external")

    plot_assignment(scenario, asgn, metric, plot_path)
    asgn.solver_name = orig_name
    print(f"  Plot saved → {plot_path}")


# ---------------------------------------------------------------------------
# Main benchmark routine
# ---------------------------------------------------------------------------

def benchmark(
    scenario_path:   str | Path,
    csv_path:        str | Path,
    solver_name:     str   = "External",
    compare_milp:    bool  = False,
    milp_time_limit: float = 120.0,
    plot:            bool  = False,
    plot_out:        Optional[str | Path] = None,
    quiet:           bool  = False,
) -> float:
    """
    Load a scenario + external assignment, evaluate the metric, and print
    a benchmark report.

    Returns
    -------
    float : the external solver's Φ score.
    """
    # ── Load inputs ───────────────────────────────────────────────────────
    scenario = load_scenario_json(scenario_path)
    asgn     = load_assignment_csv(csv_path, scenario)
    asgn.solver_name = solver_name

    metric   = MetricEngine(scenario)

    # ── Evaluate ──────────────────────────────────────────────────────────
    phi = metric.evaluate(asgn)

    if quiet:
        print(f"{phi:.6f}")
        return phi

    # ── Header ────────────────────────────────────────────────────────────
    print(f"\n{_SEP}")
    print(f"  MRTA Benchmark — {solver_name}")
    print(_SEP)
    print(f"  Scenario  : {scenario.name}")
    print(f"  Seed      : {scenario.seed}")
    print(f"  Rovers    : {scenario.num_rovers}  |  Tasks: {scenario.num_tasks}"
          f"  |  Tools: {scenario.num_tools}")
    print(f"  CSV       : {Path(csv_path).resolve()}")

    # ── Metric breakdown ──────────────────────────────────────────────────
    print()
    print(metric.format_breakdown(asgn))

    # ── Feasibility violations ────────────────────────────────────────────
    feasible, violations = metric.is_feasible(asgn)
    print()
    if feasible:
        print("  ✓ All hard constraints satisfied.")
    else:
        print(f"  ✗ {len(violations)} constraint violation(s):")
        for v in violations:
            print(f"      • {v}")

    # ── Route detail ──────────────────────────────────────────────────────
    _print_assignment_detail(scenario, asgn, metric)

    # ── MILP comparison ───────────────────────────────────────────────────
    if compare_milp:
        from solver import solve_milp

        print(f"\n{_SEP2}")
        print(f"  Running MILP B&B solver (time limit = {milp_time_limit}s)...")
        print(_SEP2)

        milp_asgn = solve_milp(
            scenario     = scenario,
            time_limit_s = milp_time_limit,
            mip_gap      = 1e-3,
            verbose      = False,
        )
        milp_metric = MetricEngine(scenario)
        milp_metric.evaluate(milp_asgn)

        print(f"  MILP status    : {milp_asgn.meta.get('status', 'N/A')}")
        print(f"  MILP solve time: {milp_asgn.solve_time_s:.2f}s")
        print()
        print(milp_metric.format_breakdown(milp_asgn))

        ext_bd  = metric.breakdown(asgn)
        milp_bd = milp_metric.breakdown(milp_asgn)
        _print_comparison_table(ext_bd, milp_bd, solver_name, milp_asgn.solve_time_s)

    # ── Plot ──────────────────────────────────────────────────────────────
    if plot:
        default_stem = Path(csv_path).stem
        out_path = Path(plot_out) if plot_out else Path(f"{default_stem}_plot.png")
        _save_plot(scenario, asgn, metric, out_path, solver_name)

    print(f"\n{_SEP}")
    print(f"  Final Φ ({solver_name}): {phi:.6f}")
    print(_SEP + "\n")

    return phi


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="test_assignment.py",
        description=(
            "Benchmark an external solver's task assignment against "
            "the formal MRTA metric."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("scenario_json", help="Path to scenario JSON file")
    p.add_argument("assignment_csv",
                   help="Path to assignment CSV (dense matrix, see module docstring)")
    p.add_argument("--solver-name",      type=str,   default="External",
                   help="Label for the external solver in the report")
    p.add_argument("--compare-milp",     action="store_true",
                   help="Run MILP B&B and print a side-by-side comparison")
    p.add_argument("--milp-time-limit",  type=float, default=120.0,
                   help="Time limit for the MILP solver [s]")
    p.add_argument("--plot",             action="store_true",
                   help="Save an assignment map PNG")
    p.add_argument("--plot-out",         type=str,   default="",
                   help="Path for the plot PNG (default: <csv_stem>_plot.png)")
    p.add_argument("--quiet",            action="store_true",
                   help="Print only the final Φ score")
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    try:
        benchmark(
            scenario_path   = args.scenario_json,
            csv_path        = args.assignment_csv,
            solver_name     = args.solver_name,
            compare_milp    = args.compare_milp,
            milp_time_limit = args.milp_time_limit,
            plot            = args.plot,
            plot_out        = args.plot_out or None,
            quiet           = args.quiet,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"\n  ✗ Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
