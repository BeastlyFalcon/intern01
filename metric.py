"""
metric.py
---------
Formal definition of the multi-rover task allocation objective and all
supporting mathematical quantities.

Notation (used throughout docstrings and comments)
---------------------------------------------------
  R   — set of rovers,  |R| = M
  T   — set of tasks,   |T| = N
  K   — set of tool types

  x[i,j]  ∈ {0,1}   — rover i is assigned to task j
  π[i]     ∈ S_N     — permutation (sequence) of tasks assigned to rover i
  s[i,j]   ≥ 0       — start time at which rover i begins task j   [s]
  c[i,j]   = s[i,j] + task_j.time_to_execute                       [s]

Objective (maximise)
--------------------
  Φ = Σ_{i,j} x[i,j] · v_j
    − λ_L · Σ_{i,j} x[i,j] · lateness(i,j)   / V_max
    − λ_W · W_max                               / T_horizon

where
  v_j          = task_j.weighted_science_value
  lateness(i,j)= max(0, c[i,j] − deadline_j)   (0 if no deadline)
  W_max        = max_i Σ_j x[i,j] · (travel_time(i,j) + exec_time_j)
  V_max        = Σ_j v_j   (normalisation constant)
  T_horizon    = scenario.mission_horizon

Constraints
-----------
  (C1) Each task assigned to at most one rover:
       Σ_i x[i,j] ≤ 1                          ∀ j
  (C2) Tool compatibility:
       x[i,j] = 0  if rover_i lacks task_j's required tool
  (C3) Energy feasibility:
       battery never drops below 0 along each rover's route
  (C4) Mission horizon:
       c[i,j] ≤ T_horizon  for all assigned (i,j)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from models import Rover, Task, Scenario, Position


# ---------------------------------------------------------------------------
# Assignment result container
# ---------------------------------------------------------------------------

@dataclass
class Assignment:
    """
    Holds a complete feasible assignment produced by any solver.

    Fields
    ------
    assignment : Dict[int, List[int]]
        Maps rover_id → ordered list of task_ids (the route).
    start_times : Dict[Tuple[int,int], float]
        Maps (rover_id, task_id) → start time [s].
    solver_name : str
    solve_time_s : float
    raw_score : Optional[float]
        Value of Φ as computed by evaluate(); set after calling evaluate().
    meta : dict
        Arbitrary solver-specific metadata (e.g. LP relaxation bound).
    """

    assignment: Dict[int, List[int]]            # rover_id → [task_id, ...]
    start_times: Dict[Tuple[int, int], float]   # (rover_id, task_id) → t_start
    solver_name: str = "unknown"
    solve_time_s: float = 0.0
    raw_score: Optional[float] = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------

    def tasks_for_rover(self, rover_id: int) -> List[int]:
        return self.assignment.get(rover_id, [])

    def num_assigned(self) -> int:
        return sum(len(v) for v in self.assignment.values())


# ---------------------------------------------------------------------------
# Core metric engine
# ---------------------------------------------------------------------------

class MetricEngine:
    """
    Computes all sub-terms of the objective Φ for a given Scenario and
    Assignment.  All methods are pure (no side effects).

    Parameters
    ----------
    scenario : Scenario
    """

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self._rover_map: Dict[int, Rover] = {r.rover_id: r for r in scenario.rovers}
        self._task_map:  Dict[int, Task]  = {t.task_id:  t for t in scenario.tasks}

    # ------------------------------------------------------------------
    # Term 1 — Science value
    # ------------------------------------------------------------------

    def science_score(self, asgn: Assignment) -> float:
        """
        Σ_{i,j} x[i,j] · v_j

        Raw sum of weighted science values for all assigned tasks.
        Not normalised — callers may normalise by self.max_science_value().
        """
        total = 0.0
        for rover_id, task_ids in asgn.assignment.items():
            for tid in task_ids:
                total += self._task_map[tid].weighted_science_value
        return total

    def max_science_value(self) -> float:
        """Σ_j v_j — upper bound on science score (all tasks completed)."""
        return sum(t.weighted_science_value for t in self.scenario.tasks)

    # ------------------------------------------------------------------
    # Term 2 — Lateness penalty
    # ------------------------------------------------------------------

    def lateness_penalty(self, asgn: Assignment) -> float:
        """
        Σ_{i,j} x[i,j] · lateness(i,j)   in seconds.

        Lateness = max(0, completion_time − deadline).
        Tasks without deadlines contribute 0.
        """
        total = 0.0
        for rover_id, task_ids in asgn.assignment.items():
            for tid in task_ids:
                task = self._task_map[tid]
                if task.deadline is None:
                    continue
                t_start = asgn.start_times.get((rover_id, tid), 0.0)
                completion = t_start + task.time_to_execute
                total += max(0.0, completion - task.deadline)
        return total

    def max_possible_lateness(self) -> float:
        """
        Rough upper-bound normalisation for lateness:
        sum of mission_horizon for every task that has a deadline.
        """
        H = self.scenario.mission_horizon
        return sum(H for t in self.scenario.tasks if t.deadline is not None) or 1.0

    # ------------------------------------------------------------------
    # Term 3 — Workload imbalance  (minimax)
    # ------------------------------------------------------------------

    def rover_workload(self, rover_id: int, asgn: Assignment) -> float:
        """
        Total time rover i spends working: travel + execution [s].
        Travel is computed along the rover's ordered route.
        """
        rover = self._rover_map[rover_id]
        task_ids = asgn.tasks_for_rover(rover_id)
        if not task_ids:
            return 0.0

        total_time = 0.0
        current_pos: Position = rover.position

        for tid in task_ids:
            task = self._task_map[tid]
            travel_t = rover.travel_time(current_pos, task.position)
            total_time += travel_t + task.time_to_execute
            current_pos = task.position

        return total_time

    def max_workload(self, asgn: Assignment) -> float:
        """W_max = max_i workload(i)."""
        if not self.scenario.rovers:
            return 0.0
        return max(
            self.rover_workload(r.rover_id, asgn)
            for r in self.scenario.rovers
        )

    def workload_vector(self, asgn: Assignment) -> Dict[int, float]:
        """Returns {rover_id: workload} for all rovers."""
        return {
            r.rover_id: self.rover_workload(r.rover_id, asgn)
            for r in self.scenario.rovers
        }

    # ------------------------------------------------------------------
    # Constraint checks
    # ------------------------------------------------------------------

    def check_tool_compatibility(self, asgn: Assignment) -> List[str]:
        """Returns list of violation strings (empty if all OK)."""
        violations = []
        for rover_id, task_ids in asgn.assignment.items():
            rover = self._rover_map[rover_id]
            for tid in task_ids:
                task = self._task_map[tid]
                if not rover.has_tool(task.required_tool):
                    violations.append(
                        f"Rover {rover_id} lacks tool {task.required_tool} "
                        f"needed by Task {tid}"
                    )
        return violations

    def check_single_assignment(self, asgn: Assignment) -> List[str]:
        """Each task must appear in at most one rover's route."""
        seen: Dict[int, int] = {}
        violations = []
        for rover_id, task_ids in asgn.assignment.items():
            for tid in task_ids:
                if tid in seen:
                    violations.append(
                        f"Task {tid} assigned to both Rover {seen[tid]} "
                        f"and Rover {rover_id}"
                    )
                else:
                    seen[tid] = rover_id
        return violations

    def check_energy_feasibility(self, asgn: Assignment) -> List[str]:
        """
        Simulates each rover's battery along its route and flags any
        time-step where battery < 0.
        """
        violations = []
        for rover_id, task_ids in asgn.assignment.items():
            rover = self._rover_map[rover_id]
            battery = rover.battery_initial
            current_pos = rover.position

            for tid in task_ids:
                task = self._task_map[tid]

                # Travel leg
                delta_travel = rover.energy_delta_travel(current_pos, task.position)
                battery = min(rover.battery_capacity, battery + delta_travel)
                if battery < -1e-6:
                    violations.append(
                        f"Rover {rover_id} runs out of energy travelling "
                        f"to Task {tid} (battery={battery:.2f} Wh)"
                    )
                    battery = 0.0

                # Execution leg
                delta_exec = rover.energy_delta_execute(task)
                battery = min(rover.battery_capacity, battery + delta_exec)
                if battery < -1e-6:
                    violations.append(
                        f"Rover {rover_id} runs out of energy executing "
                        f"Task {tid} (battery={battery:.2f} Wh)"
                    )
                    battery = 0.0

                current_pos = task.position

        return violations

    def check_mission_horizon(self, asgn: Assignment) -> List[str]:
        """Flags any task whose completion time exceeds the mission horizon."""
        H = self.scenario.mission_horizon
        violations = []
        for rover_id, task_ids in asgn.assignment.items():
            for tid in task_ids:
                t_start = asgn.start_times.get((rover_id, tid), 0.0)
                task = self._task_map[tid]
                completion = t_start + task.time_to_execute
                if completion > H + 1e-6:
                    violations.append(
                        f"Task {tid} on Rover {rover_id} completes at "
                        f"{completion:.0f}s > horizon {H:.0f}s"
                    )
        return violations

    def is_feasible(self, asgn: Assignment) -> Tuple[bool, List[str]]:
        """
        Run all hard-constraint checks.
        Returns (True, []) if feasible, (False, [violation_msgs]) otherwise.
        """
        viols = (
            self.check_tool_compatibility(asgn)
            + self.check_single_assignment(asgn)
            + self.check_energy_feasibility(asgn)
            + self.check_mission_horizon(asgn)
        )
        return len(viols) == 0, viols

    # ------------------------------------------------------------------
    # Composite objective Φ
    # ------------------------------------------------------------------

    def evaluate(self, asgn: Assignment) -> float:
        """
        Compute and return Φ for the given assignment, also storing it in
        asgn.raw_score.

        Φ = science_score / V_max
          − λ_L · lateness_penalty / max_possible_lateness
          − λ_W · max_workload / mission_horizon

        All three terms are normalised to [0, 1] before weighting so that
        λ_L and λ_W are directly comparable penalty magnitudes.

        Returns
        -------
        float
            Φ ∈ (−∞, 1].   A perfect assignment (all tasks on time, perfectly
            balanced) yields Φ close to 1.
        """
        V_max   = self.max_science_value() or 1.0
        L_max   = self.max_possible_lateness()
        T_horiz = self.scenario.mission_horizon or 1.0

        sci  = self.science_score(asgn) / V_max
        late = self.lateness_penalty(asgn) / L_max
        wmax = self.max_workload(asgn) / T_horiz

        lam_L = self.scenario.lambda_lateness
        lam_W = self.scenario.lambda_workload

        phi = sci - lam_L * late - lam_W * wmax
        asgn.raw_score = phi
        return phi

    # ------------------------------------------------------------------
    # Per-component breakdown (useful for logging / comparison tables)
    # ------------------------------------------------------------------

    def breakdown(self, asgn: Assignment) -> Dict[str, float]:
        """
        Returns a dict with all sub-terms, both raw and normalised.
        Useful for building comparison tables across solvers.
        """
        V_max   = self.max_science_value() or 1.0
        L_max   = self.max_possible_lateness()
        T_horiz = self.scenario.mission_horizon or 1.0

        sci_raw  = self.science_score(asgn)
        late_raw = self.lateness_penalty(asgn)
        wmax_raw = self.max_workload(asgn)

        lam_L = self.scenario.lambda_lateness
        lam_W = self.scenario.lambda_workload

        return {
            # Raw values
            "science_raw":       sci_raw,
            "lateness_raw_s":    late_raw,
            "max_workload_raw_s": wmax_raw,
            # Normalised
            "science_norm":      sci_raw  / V_max,
            "lateness_norm":     late_raw / L_max,
            "workload_norm":     wmax_raw / T_horiz,
            # Weighted contributions
            "sci_contrib":       sci_raw  / V_max,
            "lateness_contrib":  lam_L * late_raw / L_max,
            "workload_contrib":  lam_W * wmax_raw / T_horiz,
            # Final score
            "phi":               self.evaluate(asgn),
            # Constants
            "V_max":             V_max,
            "L_max":             L_max,
            "lambda_L":          lam_L,
            "lambda_W":          lam_W,
            "tasks_assigned":    asgn.num_assigned(),
            "tasks_total":       self.scenario.num_tasks,
        }

    def format_breakdown(self, asgn: Assignment) -> str:
        """Pretty-print the metric breakdown."""
        bd = self.breakdown(asgn)
        lines = [
            f"{'─'*52}",
            f"  Solver          : {asgn.solver_name}",
            f"  Solve time      : {asgn.solve_time_s:.3f} s",
            f"{'─'*52}",
            f"  Tasks assigned  : {bd['tasks_assigned']} / {bd['tasks_total']}",
            f"{'─'*52}",
            f"  Science score   : {bd['science_raw']:.4f}  "
            f"(norm {bd['science_norm']:.4f})  → +{bd['sci_contrib']:.4f}",
            f"  Lateness [s]    : {bd['lateness_raw_s']:.1f}  "
            f"(norm {bd['lateness_norm']:.4f})  → −{bd['lateness_contrib']:.4f}  "
            f"(λ={bd['lambda_L']})",
            f"  Max workload [s]: {bd['max_workload_raw_s']:.1f}  "
            f"(norm {bd['workload_norm']:.4f})  → −{bd['workload_contrib']:.4f}  "
            f"(λ={bd['lambda_W']})",
            f"{'─'*52}",
            f"  Φ (objective)   : {bd['phi']:.6f}",
            f"{'─'*52}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Route-timing utility  (used by solver and simulation)
# ---------------------------------------------------------------------------

def compute_start_times(
    rover: Rover,
    ordered_task_ids: List[int],
    task_map: Dict[int, Task],
    t0: float = 0.0,
) -> Dict[Tuple[int, int], float]:
    """
    Given an ordered list of task IDs for a rover, compute the start time
    of each task assuming the rover travels directly and starts the next
    task immediately after finishing the previous one.

    Parameters
    ----------
    rover : Rover
    ordered_task_ids : List[int]
    task_map : Dict[int, Task]
    t0 : float
        Mission clock at which the rover departs [s].

    Returns
    -------
    Dict[(rover_id, task_id), float]
    """
    start_times: Dict[Tuple[int, int], float] = {}
    current_pos = rover.position
    current_time = t0

    for tid in ordered_task_ids:
        task = task_map[tid]
        travel_t = rover.travel_time(current_pos, task.position)
        current_time += travel_t                      # arrive at task
        start_times[(rover.rover_id, tid)] = current_time
        current_time += task.time_to_execute          # finish task
        current_pos = task.position

    return start_times


def build_assignment_from_routes(
    routes: Dict[int, List[int]],
    scenario: Scenario,
    solver_name: str = "manual",
    solve_time_s: float = 0.0,
    meta: dict = None,
) -> Assignment:
    """
    Convenience constructor: given {rover_id: [task_id, ...]} routes,
    compute start times and return a fully populated Assignment.
    """
    task_map = {t.task_id: t for t in scenario.tasks}
    rover_map = {r.rover_id: r for r in scenario.rovers}

    all_start_times: Dict[Tuple[int, int], float] = {}
    for rover_id, task_ids in routes.items():
        rover = rover_map[rover_id]
        st = compute_start_times(rover, task_ids, task_map)
        all_start_times.update(st)

    return Assignment(
        assignment=routes,
        start_times=all_start_times,
        solver_name=solver_name,
        solve_time_s=solve_time_s,
        meta=meta or {},
    )
