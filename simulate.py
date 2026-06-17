"""
simulate.py
-----------
End-to-end simulation script for the multi-rover task allocation framework.

Workflow
--------
1. Generate a random Scenario (rovers + tasks) with a fixed seed.
2. Run the MILP Branch-and-Bound solver.
3. Evaluate the result with MetricEngine.
4. Log a full report to  outputs/run_<seed>/report.txt
5. Save an assignment plot to outputs/run_<seed>/assignment.png

Usage
-----
  python simulate.py [--seed SEED] [--rovers N] [--tasks N] [--tools N]
                     [--time-limit T] [--verbose]

Defaults: seed=42, rovers=4, tasks=10, tools=3, time_limit=120s
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from models import Rover, Task, Scenario, Position
from metric import Assignment, MetricEngine, build_assignment_from_routes
from solver import solve_milp
from generate_scenario import generate_scenario  # noqa: F401  (re-exported for back-compat)


# ---------------------------------------------------------------------------
# Colour palette for rovers / tools
# ---------------------------------------------------------------------------

ROVER_COLOURS = [
    "#E63946", "#457B9D", "#2A9D8F", "#E9C46A",
    "#F4A261", "#9B5DE5", "#F15BB5", "#00BBF9",
]

TOOL_MARKERS = ["o", "s", "^", "D", "P", "*", "X", "v"]


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(
    scenario: Scenario,
    asgn: Assignment,
    metric: MetricEngine,
    output_path: Path,
) -> None:
    """Write a detailed human-readable report to output_path."""
    task_map  = {t.task_id: t for t in scenario.tasks}
    rover_map = {r.rover_id: r for r in scenario.rovers}

    feasible, violations = metric.is_feasible(asgn)
    bd = metric.breakdown(asgn)
    wl = metric.workload_vector(asgn)

    lines: List[str] = []
    sep  = "=" * 60
    sep2 = "-" * 60

    lines += [
        sep,
        f"  Multi-Rover Task Allocation — Simulation Report",
        sep,
        f"  Scenario    : {scenario.name}",
        f"  Seed        : {scenario.seed}",
        f"  Map size    : {scenario.map_size[0]:.0f} × {scenario.map_size[1]:.0f} m",
        f"  Horizon     : {scenario.mission_horizon / 3600:.1f} h",
        f"  Rovers      : {scenario.num_rovers}",
        f"  Tasks       : {scenario.num_tasks}",
        f"  Tools       : {scenario.num_tools}",
        f"  λ_lateness  : {scenario.lambda_lateness}",
        f"  λ_workload  : {scenario.lambda_workload}",
        sep,
        "",
        scenario.feasibility_summary(),
        "",
        sep,
        f"  Solver: {asgn.solver_name}",
        f"  Status: {asgn.meta.get('status', 'N/A')}",
        f"  Solve time: {asgn.solve_time_s:.3f} s",
        sep,
        "",
        metric.format_breakdown(asgn),
        "",
        sep,
        "  Constraint Feasibility",
        sep,
        f"  Hard constraints satisfied: {'YES ✓' if feasible else 'NO ✗'}",
    ]
    if violations:
        lines += [f"  Violations ({len(violations)}):"]
        for v in violations:
            lines.append(f"    ✗ {v}")
    lines += ["", sep, "  Rover Assignments", sep]

    for rover in scenario.rovers:
        rid = rover.rover_id
        task_ids = asgn.tasks_for_rover(rid)
        wl_h = wl[rid] / 3600
        lines.append(f"\n  {rover.name}  (tools: "
                     f"{[k for k,v in enumerate(rover.toolset) if v]}, "
                     f"battery: {rover.battery_initial:.0f}/{rover.battery_capacity:.0f} Wh)")
        lines.append(f"    Workload: {wl_h:.2f} h  |  Tasks: {len(task_ids)}")
        if not task_ids:
            lines.append("    (no tasks assigned)")
            continue
        for seq, tid in enumerate(task_ids, 1):
            task = task_map[tid]
            t0 = asgn.start_times.get((rid, tid), 0.0)
            t1 = t0 + task.time_to_execute
            late = task.lateness(t1)
            dl_str = (f"{task.deadline/3600:.2f} h" if task.deadline else "—")
            lines.append(
                f"    [{seq}] {task.name:12s}  "
                f"tool={task.required_tool}  "
                f"val={task.science_value:.2f}×{task.priority:.1f}  "
                f"start={t0/3600:.2f}h  finish={t1/3600:.2f}h  "
                f"dl={dl_str}  late={late/3600:.3f}h"
            )

    lines += [
        "",
        sep,
        "  Per-Rover Workload Summary",
        sep,
    ]
    for rover in scenario.rovers:
        rid = rover.rover_id
        bar_len = int(50 * wl[rid] / max(scenario.mission_horizon, 1))
        bar = "█" * bar_len + "░" * (50 - bar_len)
        lines.append(
            f"  {rover.name:12s}  [{bar}]  "
            f"{wl[rid]/3600:.2f}h / {scenario.mission_horizon/3600:.1f}h"
        )

    lines += ["", sep, "  Task Table", sep]
    header = (f"  {'Task':12s}  {'Pos':>16s}  {'Tool':>4s}  "
              f"{'Val':>5s}  {'Pri':>4s}  {'ExecH':>6s}  {'Deadline':>9s}  "
              f"{'AssignedTo':>12s}")
    lines.append(header)
    lines.append("  " + sep2)

    assigned_to: Dict[int, str] = {}
    for rover in scenario.rovers:
        for tid in asgn.tasks_for_rover(rover.rover_id):
            assigned_to[tid] = rover.name

    for task in scenario.tasks:
        dl_s  = f"{task.deadline/3600:.1f}h" if task.deadline else "None"
        rover_name = assigned_to.get(task.task_id, "(unassigned)")
        lines.append(
            f"  {task.name:12s}  "
            f"({task.position[0]:6.1f},{task.position[1]:6.1f})  "
            f"  T{task.required_tool}  "
            f"{task.science_value:5.2f}  "
            f"×{task.priority:.1f}  "
            f"{task.time_to_execute/3600:6.2f}h  "
            f"{dl_s:>9s}  "
            f"{rover_name:>12s}"
        )

    lines += ["", sep, "  End of Report", sep]

    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Assignment plot
# ---------------------------------------------------------------------------

def plot_assignment(
    scenario: Scenario,
    asgn: Assignment,
    metric: MetricEngine,
    output_path: Path,
) -> None:
    """Save an assignment visualisation to output_path (.png)."""
    task_map  = {t.task_id: t for t in scenario.tasks}
    rover_map = {r.rover_id: r for r in scenario.rovers}
    wl = metric.workload_vector(asgn)
    bd = metric.breakdown(asgn)

    fig = plt.figure(figsize=(16, 10), facecolor="#0D1117")
    gs  = fig.add_gridspec(
        2, 2,
        width_ratios=[3, 1],
        height_ratios=[3, 1],
        hspace=0.35,
        wspace=0.3,
    )

    ax_map  = fig.add_subplot(gs[0, 0])
    ax_bar  = fig.add_subplot(gs[0, 1])
    ax_info = fig.add_subplot(gs[1, :])

    dark_bg  = "#0D1117"
    grid_col = "#21262D"
    text_col = "#C9D1D9"

    for ax in [ax_map, ax_bar, ax_info]:
        ax.set_facecolor(dark_bg)
        ax.tick_params(colors=text_col)
        for spine in ax.spines.values():
            spine.set_edgecolor(grid_col)

    W, H = scenario.map_size

    # ── MAP ──────────────────────────────────────────────────────────────
    ax_map.set_xlim(0, W)
    ax_map.set_ylim(0, H)
    ax_map.set_xlabel("x [m]", color=text_col)
    ax_map.set_ylabel("y [m]", color=text_col)
    ax_map.set_title(
        f"Assignment Map — {scenario.name}  (Φ = {bd['phi']:.4f})",
        color=text_col, fontsize=11, pad=10,
    )
    ax_map.grid(True, color=grid_col, linewidth=0.5, linestyle="--")

    # Draw all tasks (colour = tool, marker = assigned/unassigned)
    assigned_set = set()
    for task_ids in asgn.assignment.values():
        assigned_set.update(task_ids)

    for task in scenario.tasks:
        tx, ty = task.position
        tool   = task.required_tool
        col    = f"C{tool}"
        marker = TOOL_MARKERS[tool % len(TOOL_MARKERS)]
        alpha  = 1.0 if task.task_id in assigned_set else 0.3
        size   = 120 * task.weighted_science_value
        ax_map.scatter(
            tx, ty, s=size, c=col, marker=marker,
            alpha=alpha, edgecolors="white", linewidths=0.5, zorder=4,
        )
        ax_map.annotate(
            task.name.replace("Task-", "T"),
            (tx, ty), textcoords="offset points", xytext=(5, 5),
            color=text_col, fontsize=7, alpha=alpha,
        )

    # Draw rover paths
    for idx, rover in enumerate(scenario.rovers):
        col = ROVER_COLOURS[idx % len(ROVER_COLOURS)]
        task_ids = asgn.tasks_for_rover(rover.rover_id)
        if not task_ids:
            # Draw rover position only
            ax_map.scatter(
                rover.position[0], rover.position[1],
                s=200, c=col, marker="P", edgecolors="white",
                linewidths=1.2, zorder=6,
            )
            continue

        # Draw route
        positions = [rover.position] + [task_map[tid].position for tid in task_ids]
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        ax_map.plot(
            xs, ys,
            color=col, linewidth=1.5, linestyle="-", alpha=0.7, zorder=3,
        )
        # Arrowheads for direction
        for a in range(len(positions) - 1):
            dx = positions[a+1][0] - positions[a][0]
            dy = positions[a+1][1] - positions[a][1]
            mx = (positions[a][0] + positions[a+1][0]) / 2
            my = (positions[a][1] + positions[a+1][1]) / 2
            norm = np.hypot(dx, dy) or 1
            ax_map.annotate(
                "", xy=(mx + dx/norm*0.1, my + dy/norm*0.1),
                xytext=(mx - dx/norm*0.1, my - dy/norm*0.1),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
            )

        # Rover start marker
        ax_map.scatter(
            rover.position[0], rover.position[1],
            s=200, c=col, marker="P", edgecolors="white",
            linewidths=1.2, zorder=6,
        )
        ax_map.annotate(
            rover.name.replace("Rover-", "R"),
            rover.position, textcoords="offset points", xytext=(6, -10),
            color=col, fontsize=8, fontweight="bold",
        )

        # Sequence numbers on tasks
        for seq, tid in enumerate(task_ids, 1):
            tp = task_map[tid].position
            ax_map.annotate(
                str(seq), tp,
                textcoords="offset points", xytext=(-9, -9),
                color=col, fontsize=7, fontweight="bold",
            )

    # Legend: tools
    tool_patches = [
        mpatches.Patch(
            color=f"C{k}",
            label=f"Tool {k}  ({sum(1 for t in scenario.tasks if t.required_tool==k)} tasks)"
        )
        for k in range(scenario.num_tools)
    ]
    rover_patches = [
        mpatches.Patch(color=ROVER_COLOURS[i % len(ROVER_COLOURS)], label=r.name)
        for i, r in enumerate(scenario.rovers)
    ]
    legend = ax_map.legend(
        handles=tool_patches + rover_patches,
        loc="lower left", fontsize=7,
        facecolor=dark_bg, edgecolor=grid_col, labelcolor=text_col,
        ncol=2,
    )

    # ── WORKLOAD BAR CHART ────────────────────────────────────────────────
    rover_names = [r.name.replace("Rover-", "R") for r in scenario.rovers]
    workloads_h = [wl[r.rover_id] / 3600 for r in scenario.rovers]
    colours     = [ROVER_COLOURS[i % len(ROVER_COLOURS)] for i in range(scenario.num_rovers)]
    horizon_h   = scenario.mission_horizon / 3600

    bars = ax_bar.barh(rover_names, workloads_h, color=colours, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax_bar.axvline(horizon_h, color="#FF6B6B", linestyle="--", linewidth=1, label=f"Horizon ({horizon_h:.0f}h)")
    ax_bar.set_xlabel("Workload [h]", color=text_col)
    ax_bar.set_title("Rover Workloads", color=text_col, fontsize=10)
    ax_bar.set_xlim(0, horizon_h * 1.05)

    for bar, wh in zip(bars, workloads_h):
        ax_bar.text(
            wh + 0.05, bar.get_y() + bar.get_height() / 2,
            f"{wh:.1f}h", va="center", color=text_col, fontsize=8,
        )

    ax_bar.legend(facecolor=dark_bg, edgecolor=grid_col, labelcolor=text_col, fontsize=8)

    # ── INFO PANEL ────────────────────────────────────────────────────────
    ax_info.axis("off")
    info_text = (
        f"Solver: {asgn.solver_name}   |   "
        f"Status: {asgn.meta.get('status','N/A')}   |   "
        f"Solve time: {asgn.solve_time_s:.2f}s   |   "
        f"Assigned: {bd['tasks_assigned']}/{bd['tasks_total']} tasks\n"
        f"Science: {bd['science_norm']:.3f} (norm)   |   "
        f"Lateness penalty: {bd['lateness_contrib']:.3f}   |   "
        f"Workload penalty: {bd['workload_contrib']:.3f}   |   "
        f"Φ (objective): {bd['phi']:.4f}"
    )
    ax_info.text(
        0.5, 0.5, info_text,
        transform=ax_info.transAxes,
        ha="center", va="center",
        color=text_col, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=grid_col, edgecolor=text_col, alpha=0.8),
    )

    fig.suptitle(
        "Multi-Rover Task Allocation — MILP B&B Solution",
        color=text_col, fontsize=13, fontweight="bold", y=0.98,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=dark_bg)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Rover Task Allocation Simulation"
    )
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--rovers",     type=int,   default=4)
    parser.add_argument("--tasks",      type=int,   default=10)
    parser.add_argument("--tools",      type=int,   default=3)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--verbose",    action="store_true")
    parser.add_argument("--out-dir",    type=str,   default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / f"run_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Multi-Rover Task Allocation Simulation")
    print(f"{'='*60}")
    print(f"  Seed={args.seed}, Rovers={args.rovers}, "
          f"Tasks={args.tasks}, Tools={args.tools}")
    print(f"  Time limit: {args.time_limit}s")
    print(f"  Output dir: {out_dir}")
    print(f"{'='*60}\n")

    # ── Generate scenario ─────────────────────────────────────────────
    print("[1/4] Generating scenario...")
    scenario = generate_scenario(
        num_rovers      = args.rovers,
        num_tasks       = args.tasks,
        num_tools       = args.tools,
        seed            = args.seed,
    )
    print(scenario.feasibility_summary())

    # ── Solve ─────────────────────────────────────────────────────────
    print(f"\n[2/4] Running MILP B&B solver (limit={args.time_limit}s)...")
    asgn = solve_milp(
        scenario      = scenario,
        time_limit_s  = args.time_limit,
        mip_gap       = 1e-3,
        verbose       = args.verbose,
    )
    print(f"  Status    : {asgn.meta.get('status')}")
    print(f"  Solve time: {asgn.solve_time_s:.3f}s")

    # ── Evaluate ──────────────────────────────────────────────────────
    print("\n[3/4] Evaluating metric...")
    metric = MetricEngine(scenario)
    metric.evaluate(asgn)
    print(metric.format_breakdown(asgn))

    feasible, viols = metric.is_feasible(asgn)
    if not feasible:
        print(f"\n  ⚠  {len(viols)} constraint violation(s) detected:")
        for v in viols:
            print(f"     ✗ {v}")
    else:
        print("\n  ✓ All hard constraints satisfied.")

    # ── Write outputs ─────────────────────────────────────────────────
    print("\n[4/4] Writing outputs...")

    report_path = out_dir / "report.txt"
    write_report(scenario, asgn, metric, report_path)
    print(f"  Report  → {report_path}")

    plot_path = out_dir / "assignment.png"
    plot_assignment(scenario, asgn, metric, plot_path)
    print(f"  Plot    → {plot_path}")

    print(f"\n{'='*60}")
    print(f"  Done.  Φ = {asgn.raw_score:.6f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
