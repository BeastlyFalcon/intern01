"""
generate_scenario.py
--------------------
Generates a random multi-rover task allocation scenario and serialises it to
a JSON file that external solvers (e.g. CBBA) can consume directly.

The JSON schema mirrors the Python dataclasses in models.py exactly —
one ``rovers`` array and one ``tasks`` array, each with the same fields and
types defined in Rover / Task / Scenario.  A top-level ``scenario`` object
carries the global parameters.

Usage (CLI)
-----------
  python generate_scenario.py [options]

  Options
  -------
  --seed        INT    RNG seed for reproducibility          [default: 42]
  --rovers      INT    Number of rovers                      [default: 4]
  --tasks       INT    Number of tasks                       [default: 10]
  --tools       INT    Number of distinct tool types         [default: 3]
  --horizon     FLOAT  Mission horizon [s]                   [default: 86400]
  --lambda-l    FLOAT  Lateness penalty weight λ_L           [default: 0.5]
  --lambda-w    FLOAT  Workload penalty weight λ_W           [default: 0.3]
  --map-w       FLOAT  Map width  [m]                        [default: 1000]
  --map-h       FLOAT  Map height [m]                        [default: 1000]
  --name        STR    Scenario name                         [default: auto]
  --out         PATH   Output JSON file path                 [default: scenario_<seed>.json]
  --quiet              Suppress summary printout

Usage (module)
--------------
  from generate_scenario import generate_scenario, scenario_to_dict, save_scenario_json

  scenario = generate_scenario(num_rovers=4, num_tasks=10, num_tools=3, seed=42)
  save_scenario_json(scenario, "scenario_42.json")

Physics constants (intentionally fixed — not CLI-configurable)
--------------------------------------------------------------
  rover speed       : 1.0   m/s
  travel power      : 50    W
  solar panel rate  : 30    W
  battery capacity  : 500   Wh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from models import Rover, Task, Scenario, Position


# ---------------------------------------------------------------------------
# Physics constants
# ---------------------------------------------------------------------------

_ROVER_SPEED       = 1.0    # m/s
_TRAVEL_POWER      = 50.0   # W
_SOLAR_RATE        = 30.0   # W
_BATTERY_CAPACITY  = 500.0  # Wh


# ---------------------------------------------------------------------------
# Scenario generator
# ---------------------------------------------------------------------------

def generate_scenario(
    num_rovers:      int   = 4,
    num_tasks:       int   = 10,
    num_tools:       int   = 3,
    map_size:        Tuple[float, float] = (1000.0, 1000.0),
    mission_horizon: float = 86400.0,
    lambda_lateness: float = 0.5,
    lambda_workload: float = 0.3,
    seed:            Optional[int] = 42,
    name:            str  = "",
) -> Scenario:
    """
    Generate a random but reproducible Scenario.

    Design choices
    --------------
    Toolset coverage
        Rovers 0 … num_tools-1 each receive their index tool guaranteed,
        ensuring every tool type is covered.  All rovers may pick up
        additional tools with 30 % probability per slot.  Any rover that
        ends up without a tool gets tool-0 as a fallback.

    Science values
        Uniform random in [0.3, 1.0] with a centre-of-map bonus up to 0.3,
        capped at 1.0.

    Deadlines
        60 % of tasks receive a soft deadline uniformly drawn from
        [0.3, 0.9] × mission_horizon.

    Battery
        Initial charge is randomly 60–100 % of capacity.

    Parameters
    ----------
    num_rovers, num_tasks, num_tools : int
    map_size : (width, height) in metres
    mission_horizon : float   — total mission duration [s]
    lambda_lateness : float   — λ_L weight in objective
    lambda_workload : float   — λ_W weight in objective
    seed : int | None         — RNG seed; None → non-reproducible
    name : str                — human-readable scenario label

    Returns
    -------
    Scenario
    """
    rng = np.random.default_rng(seed)
    W, H = map_size

    scenario_name = name or f"Scenario_r{num_rovers}_t{num_tasks}_k{num_tools}_s{seed}"

    # ── Rovers ────────────────────────────────────────────────────────────
    rovers: List[Rover] = []

    for i in range(num_rovers):
        toolset = [False] * num_tools

        # Guaranteed coverage: rover i carries tool i for i < num_tools
        if i < num_tools:
            toolset[i] = True

        # Random additional tools (30 % probability per slot)
        for k in range(num_tools):
            if not toolset[k] and rng.random() < 0.3:
                toolset[k] = True

        # Fallback: ensure no rover is entirely toolless
        if not any(toolset):
            toolset[0] = True

        pos: Position = (
            float(rng.uniform(0, W)),
            float(rng.uniform(0, H)),
        )
        batt_init = float(rng.uniform(0.6, 1.0)) * _BATTERY_CAPACITY

        rovers.append(Rover(
            rover_id         = i,
            position         = pos,
            toolset          = toolset,
            battery_capacity = _BATTERY_CAPACITY,
            battery_initial  = batt_init,
            solar_panel_rate = _SOLAR_RATE,
            speed            = _ROVER_SPEED,
            travel_power     = _TRAVEL_POWER,
            mass             = float(rng.uniform(18, 25)),
        ))

    # ── Tasks ─────────────────────────────────────────────────────────────
    tasks: List[Task] = []
    cx, cy = W / 2, H / 2
    max_dist = float(np.sqrt(cx**2 + cy**2))

    for j in range(num_tasks):
        tool_req = int(rng.integers(0, num_tools))

        tx = float(rng.uniform(0, W))
        ty = float(rng.uniform(0, H))
        dist_from_centre = float(np.sqrt((tx - cx) ** 2 + (ty - cy) ** 2))
        base_val      = float(rng.uniform(0.3, 1.0))
        centre_bonus  = 0.3 * (1.0 - dist_from_centre / max_dist)
        science_val   = min(1.0, base_val + centre_bonus)

        exec_time        = float(rng.uniform(600, 7200))          # 10 min – 2 h
        instrument_power = float(rng.uniform(20, 80))             # W
        energy_exec      = instrument_power * exec_time / 3600.0  # Wh

        deadline: Optional[float] = (
            float(rng.uniform(0.3, 0.9)) * mission_horizon
            if rng.random() < 0.6
            else None
        )

        priority = float(rng.choice([1.0, 1.0, 1.0, 1.5, 2.0]))  # 20 % high-priority

        tasks.append(Task(
            task_id           = j,
            position          = (tx, ty),
            science_value     = science_val,
            required_tool     = tool_req,
            energy_to_execute = energy_exec,
            time_to_execute   = exec_time,
            deadline          = deadline,
            priority          = priority,
        ))

    return Scenario(
        rovers          = rovers,
        tasks           = tasks,
        num_tools       = num_tools,
        map_size        = map_size,
        lambda_lateness = lambda_lateness,
        lambda_workload = lambda_workload,
        mission_horizon = mission_horizon,
        name            = scenario_name,
        seed            = seed,
    )


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------

def scenario_to_dict(scenario: Scenario) -> Dict[str, Any]:
    """
    Convert a Scenario to a plain Python dict that maps 1-to-1 with the
    models.py dataclasses — suitable for JSON serialisation.

    JSON schema
    -----------
    {
      "scenario": {
        "name":            str,
        "seed":            int | null,
        "num_rovers":      int,
        "num_tasks":       int,
        "num_tools":       int,
        "map_size":        [float, float],        // [width_m, height_m]
        "mission_horizon": float,                  // seconds
        "lambda_lateness": float,
        "lambda_workload": float
      },
      "rovers": [
        {
          "rover_id":         int,
          "name":             str,
          "position":         [float, float],      // [x_m, y_m]
          "toolset":          [bool, ...],         // length == num_tools
          "battery_capacity": float,               // Wh
          "battery_initial":  float,               // Wh
          "solar_panel_rate": float,               // W
          "speed":            float,               // m/s
          "travel_power":     float,               // W
          "mass":             float                // kg
        },
        ...
      ],
      "tasks": [
        {
          "task_id":           int,
          "name":              str,
          "position":          [float, float],     // [x_m, y_m]
          "science_value":     float,              // [0, 1]
          "required_tool":     int,               // index into rover.toolset
          "energy_to_execute": float,              // Wh
          "time_to_execute":   float,              // seconds
          "deadline":          float | null,       // seconds from mission start
          "priority":          float               // multiplicative weight
        },
        ...
      ]
    }
    """
    rovers_list = []
    for r in scenario.rovers:
        rovers_list.append({
            "rover_id":         r.rover_id,
            "name":             r.name,
            "position":         list(r.position),
            "toolset":          list(r.toolset),
            "battery_capacity": r.battery_capacity,
            "battery_initial":  r.battery_initial,
            "solar_panel_rate": r.solar_panel_rate,
            "speed":            r.speed,
            "travel_power":     r.travel_power,
            "mass":             r.mass,
        })

    tasks_list = []
    for t in scenario.tasks:
        tasks_list.append({
            "task_id":           t.task_id,
            "name":              t.name,
            "position":          list(t.position),
            "science_value":     t.science_value,
            "required_tool":     t.required_tool,
            "energy_to_execute": t.energy_to_execute,
            "time_to_execute":   t.time_to_execute,
            "deadline":          t.deadline,       # float or null
            "priority":          t.priority,
        })

    return {
        "scenario": {
            "name":            scenario.name,
            "seed":            scenario.seed,
            "num_rovers":      scenario.num_rovers,
            "num_tasks":       scenario.num_tasks,
            "num_tools":       scenario.num_tools,
            "map_size":        list(scenario.map_size),
            "mission_horizon": scenario.mission_horizon,
            "lambda_lateness": scenario.lambda_lateness,
            "lambda_workload": scenario.lambda_workload,
        },
        "rovers": rovers_list,
        "tasks":  tasks_list,
    }


def dict_to_scenario(d: Dict[str, Any]) -> Scenario:
    """
    Reconstruct a Scenario from a dict produced by scenario_to_dict()
    (or from a saved JSON file).  Used by test_assignment.py.
    """
    sc = d["scenario"]

    rovers = []
    for r in d["rovers"]:
        rovers.append(Rover(
            rover_id         = r["rover_id"],
            position         = tuple(r["position"]),
            toolset          = list(r["toolset"]),
            battery_capacity = r["battery_capacity"],
            battery_initial  = r["battery_initial"],
            solar_panel_rate = r["solar_panel_rate"],
            speed            = r["speed"],
            travel_power     = r["travel_power"],
            mass             = r.get("mass", 20.0),
            name             = r.get("name", ""),
        ))

    tasks = []
    for t in d["tasks"]:
        tasks.append(Task(
            task_id           = t["task_id"],
            position          = tuple(t["position"]),
            science_value     = t["science_value"],
            required_tool     = t["required_tool"],
            energy_to_execute = t["energy_to_execute"],
            time_to_execute   = t["time_to_execute"],
            deadline          = t.get("deadline"),
            priority          = t.get("priority", 1.0),
            name              = t.get("name", ""),
        ))

    return Scenario(
        rovers          = rovers,
        tasks           = tasks,
        num_tools       = sc["num_tools"],
        map_size        = tuple(sc["map_size"]),
        lambda_lateness = sc["lambda_lateness"],
        lambda_workload = sc["lambda_workload"],
        mission_horizon = sc["mission_horizon"],
        name            = sc["name"],
        seed            = sc.get("seed"),
    )


def save_scenario_json(scenario: Scenario, path: str | Path) -> None:
    """Serialise scenario to JSON at the given path."""
    data = scenario_to_dict(scenario)
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_scenario_json(path: str | Path) -> Scenario:
    """Load and deserialise a scenario from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict_to_scenario(data)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="generate_scenario.py",
        description="Generate a random MRTA scenario and save it as JSON.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seed",     type=int,   default=42,      help="RNG seed")
    p.add_argument("--rovers",   type=int,   default=4,       help="Number of rovers")
    p.add_argument("--tasks",    type=int,   default=10,      help="Number of tasks")
    p.add_argument("--tools",    type=int,   default=3,       help="Number of tool types")
    p.add_argument("--horizon",  type=float, default=86400.0, help="Mission horizon [s]")
    p.add_argument("--lambda-l", type=float, default=0.5,     help="Lateness penalty weight λ_L",
                   dest="lambda_l")
    p.add_argument("--lambda-w", type=float, default=0.3,     help="Workload penalty weight λ_W",
                   dest="lambda_w")
    p.add_argument("--map-w",    type=float, default=1000.0,  help="Map width [m]",  dest="map_w")
    p.add_argument("--map-h",    type=float, default=1000.0,  help="Map height [m]", dest="map_h")
    p.add_argument("--name",     type=str,   default="",      help="Scenario name (auto if omitted)")
    p.add_argument("--out",      type=str,   default="",      help="Output JSON path (auto if omitted)")
    p.add_argument("--quiet",    action="store_true",          help="Suppress summary output")
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    scenario = generate_scenario(
        num_rovers      = args.rovers,
        num_tasks       = args.tasks,
        num_tools       = args.tools,
        map_size        = (args.map_w, args.map_h),
        mission_horizon = args.horizon,
        lambda_lateness = args.lambda_l,
        lambda_workload = args.lambda_w,
        seed            = args.seed,
        name            = args.name,
    )

    out_path = Path(args.out) if args.out else Path(f"scenario_{args.seed}.json")
    save_scenario_json(scenario, out_path)

    if not args.quiet:
        print(f"\n{'='*60}")
        print(f"  MRTA Scenario Generator")
        print(f"{'='*60}")
        print(scenario.feasibility_summary())
        print(f"\n  Physics (fixed)")
        print(f"    Speed          : {_ROVER_SPEED} m/s")
        print(f"    Travel power   : {_TRAVEL_POWER} W")
        print(f"    Solar rate     : {_SOLAR_RATE} W")
        print(f"    Battery cap    : {_BATTERY_CAPACITY} Wh")
        print(f"\n  Output → {out_path.resolve()}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
