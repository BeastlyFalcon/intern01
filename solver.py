"""
solver.py
---------
Full Mixed-Integer Linear Program (MILP) Branch-and-Bound solver for the
multi-rover task allocation problem, implemented via CVXPY + HiGHS.

Problem formulation
===================

Decision variables
------------------
  x[i,j]   ∈ {0,1}     rover i is assigned task j
  y[i,j,k] ∈ {0,1}     task j is the k-th task in rover i's route
                        (used to determine ordering / travel costs)
  s[i,j]   ≥ 0         start time of task j on rover i  [s]
  l[i,j]   ≥ 0         lateness of task j on rover i    [s]  (soft)
  W         ≥ 0         max rover workload               [s]  (minimax)

Objective (maximise Φ)
----------------------
  Φ = (1/V_max) Σ_{i,j} x[i,j]·v_j
    − (λ_L / L_max) Σ_{i,j} l[i,j]
    − (λ_W / T_H)   W

Constraints
-----------
  (C1)  Σ_i x[i,j] ≤ 1                                     ∀ j
  (C2)  x[i,j] = 0   if rover_i lacks task_j's tool         ∀ i,j
  (C3)  s[i,j] ≥ 0                                          ∀ i,j
  (C4)  Completion within horizon:
        s[i,j] + τ_j · x[i,j] ≤ T_H                        ∀ i,j
  (C5)  Lateness linearisation:
        l[i,j] ≥ s[i,j] + τ_j − d_j   (when x[i,j]=1)      ∀ j with deadline
        l[i,j] ≥ 0
  (C6)  Ordering / travel times via big-M:
        For each rover i and ordered pair of tasks (j,k) assigned to it,
        s[i,k] ≥ s[i,j] + τ_j + travel(i,j→k) − M·(1−z[i,j,k])
        z[i,j,k] ∈ {0,1}  : task j precedes task k on rover i's route
        z[i,j,k] + z[i,k,j] = x[i,j] + x[i,k] − 1  (if both assigned)
  (C7)  First task travel from rover's start position:
        s[i,j] ≥ travel(rover_i.pos → task_j.pos) − M·(1−f[i,j])
        f[i,j] ∈ {0,1} : task j is the *first* task of rover i
  (C8)  Workload ≥ time at which rover i finishes its last task:
        W ≥ s[i,j] + τ_j · x[i,j]                          ∀ i,j
  (C9)  Energy feasibility (linearised, per-leg):
        Approximated by a total-energy budget constraint:
          Σ_j x[i,j] · |ΔE_travel(i,*→j)| + Σ_j x[i,j] · |ΔE_exec(j)|
            ≤ battery_i + solar_rate_i · W / 3600
        This is an outer relaxation; exact sequential energy is verified
        post-solve by MetricEngine.check_energy_feasibility().

Notes
-----
* The ordering sub-problem (C6) introduces O(M·N²) binary variables.
  For large instances this becomes expensive — use the CBBA heuristic instead.
* HiGHS is invoked via CVXPY's MILP interface (solver=cp.HIGHS).
* The solver respects a time-limit (default 300 s) and returns the best
  incumbent found within that limit.
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np

from models import Rover, Task, Scenario
from metric import Assignment, MetricEngine, build_assignment_from_routes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _travel_time(rover: Rover, pos_a, pos_b) -> float:
    return rover.travel_time(tuple(pos_a), tuple(pos_b))


def _energy_cost_travel(rover: Rover, pos_a, pos_b) -> float:
    """Energy consumed (positive = drain) travelling from a to b [Wh]."""
    return -rover.energy_delta_travel(tuple(pos_a), tuple(pos_b))


def _energy_cost_execute(rover: Rover, task: Task) -> float:
    """Energy consumed (positive = drain) executing a task [Wh]."""
    return -rover.energy_delta_execute(task)


# ---------------------------------------------------------------------------
# Main solver class
# ---------------------------------------------------------------------------

class MILPSolver:
    """
    Branch-and-Bound MILP solver for the multi-rover task allocation problem.

    Parameters
    ----------
    scenario : Scenario
    time_limit_s : float
        Wall-clock time budget for HiGHS B&B [s].  Default 300.
    mip_gap : float
        Relative optimality gap at which to stop.  Default 1e-3 (0.1%).
    verbose : bool
        Print HiGHS solver output.
    """

    def __init__(
        self,
        scenario: Scenario,
        time_limit_s: float = 300.0,
        mip_gap: float = 1e-3,
        verbose: bool = False,
    ) -> None:
        self.scenario    = scenario
        self.time_limit  = time_limit_s
        self.mip_gap     = mip_gap
        self.verbose     = verbose
        self._metric     = MetricEngine(scenario)

        self.M_idx = scenario.num_rovers
        self.N_idx = scenario.num_tasks
        self.rovers = scenario.rovers
        self.tasks  = scenario.tasks

        # Pre-compute static matrices
        self._build_matrices()

    # ------------------------------------------------------------------
    # Pre-computation
    # ------------------------------------------------------------------

    def _build_matrices(self) -> None:
        M, N = self.M_idx, self.N_idx
        rovers, tasks = self.rovers, self.tasks

        # Travel time from rover start → task j
        self.tt_start = np.zeros((M, N))
        for i, r in enumerate(rovers):
            for j, t in enumerate(tasks):
                self.tt_start[i, j] = _travel_time(r, r.position, t.position)

        # Travel time between tasks (rover-independent — same speed used;
        # adjust if terrain-dependent speed is added)
        self.tt_task = np.zeros((M, N, N))
        for i, r in enumerate(rovers):
            for j, tj in enumerate(tasks):
                for k, tk in enumerate(tasks):
                    if j != k:
                        self.tt_task[i, j, k] = _travel_time(r, tj.position, tk.position)

        # Science values
        self.v = np.array([t.weighted_science_value for t in tasks])

        # Execution times
        self.tau = np.array([t.time_to_execute for t in tasks])

        # Deadlines (inf if no deadline)
        self.d = np.array([
            t.deadline if t.deadline is not None else np.inf
            for t in tasks
        ])

        # Tool compatibility mask  C[i,j] = 1 if rover i can do task j
        self.C = np.zeros((M, N), dtype=int)
        for i, r in enumerate(rovers):
            for j, t in enumerate(tasks):
                self.C[i, j] = 1 if r.has_tool(t.required_tool) else 0

        # Energy budgets
        self.e_travel = np.zeros((M, N))   # energy cost rover i → task j
        self.e_exec   = np.zeros((M, N))   # energy cost executing task j by rover i
        self.e_budget = np.zeros(M)        # initial battery [Wh]
        for i, r in enumerate(rovers):
            for j, t in enumerate(tasks):
                self.e_travel[i, j] = _energy_cost_travel(r, r.position, t.position)
                self.e_exec[i, j]   = max(0.0, _energy_cost_execute(r, t))
            self.e_budget[i] = r.battery_initial

        # Big-M constant (generous upper bound on time differences)
        self.BIG_M = 2.0 * self.scenario.mission_horizon

        # Normalisation constants
        self.V_max   = self._metric.max_science_value() or 1.0
        self.L_max   = self._metric.max_possible_lateness() or 1.0
        self.T_horiz = self.scenario.mission_horizon or 1.0

    # ------------------------------------------------------------------
    # Build and solve the MILP
    # ------------------------------------------------------------------

    def solve(self) -> Assignment:
        """
        Formulate and solve the MILP.  Returns the best Assignment found.
        """
        M, N   = self.M_idx, self.N_idx
        BIG_M  = self.BIG_M
        T_H    = self.T_horiz
        lam_L  = self.scenario.lambda_lateness
        lam_W  = self.scenario.lambda_workload

        # ── Decision variables ──────────────────────────────────────────
        # Assignment
        x = cp.Variable((M, N), boolean=True, name="x")

        # Ordering: z[i,j,k] = 1 means task j precedes task k on rover i
        z = cp.Variable((M, N, N), boolean=True, name="z")

        # Start times
        s = cp.Variable((M, N), nonneg=True, name="s")

        # Lateness (soft penalty)
        l = cp.Variable((M, N), nonneg=True, name="l")

        # Max workload (scalar, minimax)
        W = cp.Variable(nonneg=True, name="W")

        # ── Constraints ─────────────────────────────────────────────────
        constrs = []

        # (C1) Each task assigned to at most one rover
        constrs += [cp.sum(x, axis=0) <= 1]

        # (C2) Tool compatibility — zero out incompatible pairs
        for i in range(M):
            for j in range(N):
                if self.C[i, j] == 0:
                    constrs.append(x[i, j] == 0)

        # (C3) Start times non-negative — enforced by nonneg=True on s

        # (C4) Completion within horizon
        for i in range(M):
            for j in range(N):
                constrs.append(
                    s[i, j] + self.tau[j] * x[i, j] <= T_H
                )

        # (C5) Lateness linearisation
        for i in range(M):
            for j in range(N):
                if np.isinf(self.d[j]):
                    constrs.append(l[i, j] == 0)
                else:
                    # l[i,j] ≥ s[i,j] + τ_j − d_j  (only active when x[i,j]=1)
                    # Big-M relaxation: l[i,j] ≥ s[i,j] + τ_j − d_j − BIG_M·(1−x[i,j])
                    constrs.append(
                        l[i, j] >= s[i, j] + self.tau[j] - self.d[j]
                                   - BIG_M * (1 - x[i, j])
                    )

        # (C6) Ordering / inter-task travel (big-M precedence)
        # z[i,j,k]=1 ⟹ s[i,k] ≥ s[i,j] + τ_j + tt(j→k)
        for i in range(M):
            for j in range(N):
                for k in range(N):
                    if j == k:
                        constrs.append(z[i, j, k] == 0)
                        continue
                    # Precedence timing
                    constrs.append(
                        s[i, k] >= s[i, j] + self.tau[j]
                                   + self.tt_task[i, j, k]
                                   - BIG_M * (1 - z[i, j, k])
                    )
                    # z[i,j,k] can only be 1 if both tasks assigned to rover i
                    constrs.append(z[i, j, k] <= x[i, j])
                    constrs.append(z[i, j, k] <= x[i, k])

        # Exactly one ordering between each pair (if both assigned to same rover)
        for i in range(M):
            for j in range(N):
                for k in range(j + 1, N):
                    # z[j→k] + z[k→j] = x[i,j] + x[i,k] - 1  iff both assigned
                    # Relaxed: z[j→k] + z[k→j] ≥ x[i,j] + x[i,k] - 1
                    constrs.append(
                        z[i, j, k] + z[i, k, j] >= x[i, j] + x[i, k] - 1
                    )
                    constrs.append(z[i, j, k] + z[i, k, j] <= 1)

        # (C7) First task: start time ≥ travel from rover's initial position
        # A task j is "first" for rover i if x[i,j]=1 and no k precedes j.
        # Big-M formulation: s[i,j] ≥ tt_start[i,j] − BIG_M·(1 − first[i,j])
        # where first[i,j] = x[i,j] − Σ_{k≠j} z[i,k,j]
        for i in range(M):
            for j in range(N):
                # Number of tasks that precede j on rover i
                predecessors_ij = cp.sum(z[i, :, j]) - z[i, j, j]  # z[j,j]=0
                # s[i,j] ≥ tt_start[i,j] when j is first (no predecessor)
                # Equivalently: s[i,j] ≥ tt_start[i,j] − BIG_M·predecessors_ij
                #               and s[i,j] ≥ tt_start[i,j] − BIG_M·(1−x[i,j])
                constrs.append(
                    s[i, j] >= self.tt_start[i, j]
                               - BIG_M * predecessors_ij
                               - BIG_M * (1 - x[i, j])
                )

        # (C8) Minimax workload: W ≥ completion time of every assigned task
        for i in range(M):
            for j in range(N):
                constrs.append(
                    W >= s[i, j] + self.tau[j] * x[i, j]
                )

        # (C9) Approximate energy budget (outer relaxation)
        for i in range(M):
            rover = self.rovers[i]
            # Total energy drained ≤ initial battery + solar gained over W hours
            energy_drained = cp.sum(
                cp.multiply(x[i, :], self.e_travel[i, :])
                + cp.multiply(x[i, :], self.e_exec[i, :])
            )
            solar_gained = rover.solar_panel_rate * W / 3600.0
            constrs.append(
                energy_drained <= self.e_budget[i] + solar_gained
            )

        # ── Objective ───────────────────────────────────────────────────
        science_term  = cp.sum(cp.multiply(x, self.v)) / self.V_max
        lateness_term = cp.sum(l) / self.L_max
        workload_term = W / self.T_horiz

        objective = cp.Maximize(
            science_term
            - lam_L * lateness_term
            - lam_W * workload_term
        )

        # ── Solve ────────────────────────────────────────────────────────
        problem = cp.Problem(objective, constrs)

        t_start = time.perf_counter()
        try:
            problem.solve(
                solver=cp.HIGHS,
                verbose=self.verbose,
                time_limit=self.time_limit,
                mip_rel_gap=self.mip_gap,
            )
        except cp.SolverError as exc:
            warnings.warn(f"HiGHS solver error: {exc}")
        t_end = time.perf_counter()
        solve_time = t_end - t_start

        # ── Extract solution ─────────────────────────────────────────────
        status = problem.status
        obj_val = problem.value

        if x.value is None:
            # Infeasible or solver failed
            return Assignment(
                assignment={r.rover_id: [] for r in self.rovers},
                start_times={},
                solver_name="MILP-BnB",
                solve_time_s=solve_time,
                raw_score=None,
                meta={"status": status, "obj_value": None},
            )

        x_val = np.round(x.value).astype(int)
        s_val = s.value if s.value is not None else np.zeros((M, N))
        z_val = np.round(z.value).astype(int) if z.value is not None else np.zeros((M, N, N))

        routes, start_times = self._extract_routes(x_val, s_val, z_val)

        meta = {
            "status":    status,
            "obj_value": float(obj_val) if obj_val is not None else None,
            "mip_gap":   self.mip_gap,
            "time_limit": self.time_limit,
        }

        asgn = Assignment(
            assignment=routes,
            start_times=start_times,
            solver_name="MILP-BnB (HiGHS)",
            solve_time_s=solve_time,
            meta=meta,
        )

        # Evaluate and store score
        self._metric.evaluate(asgn)
        return asgn

    # ------------------------------------------------------------------
    # Route extraction from binary solution
    # ------------------------------------------------------------------

    def _extract_routes(
        self,
        x_val: np.ndarray,
        s_val: np.ndarray,
        z_val: np.ndarray,
    ) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], float]]:
        """
        Reconstruct ordered routes from the (x, s, z) solution arrays.

        Strategy: for each rover, collect assigned tasks and sort them by
        their start times s[i,j] (ties broken by z ordering).
        """
        routes: Dict[int, List[int]] = {}
        start_times: Dict[Tuple[int, int], float] = {}

        for i, rover in enumerate(self.rovers):
            assigned = [
                j for j in range(self.N_idx)
                if x_val[i, j] == 1
            ]
            if not assigned:
                routes[rover.rover_id] = []
                continue

            # Sort by start time to recover the ordered sequence
            assigned.sort(key=lambda j: s_val[i, j])

            task_ids = [self.tasks[j].task_id for j in assigned]
            routes[rover.rover_id] = task_ids

            for j in assigned:
                t_start_val = float(s_val[i, j])
                start_times[(rover.rover_id, self.tasks[j].task_id)] = t_start_val

        return routes, start_times


# ---------------------------------------------------------------------------
# Convenience top-level function
# ---------------------------------------------------------------------------

def solve_milp(
    scenario: Scenario,
    time_limit_s: float = 300.0,
    mip_gap: float = 1e-3,
    verbose: bool = False,
) -> Assignment:
    """
    Convenience wrapper: build a MILPSolver and return the Assignment.

    Parameters
    ----------
    scenario : Scenario
    time_limit_s : float
    mip_gap : float
    verbose : bool

    Returns
    -------
    Assignment
    """
    solver = MILPSolver(
        scenario=scenario,
        time_limit_s=time_limit_s,
        mip_gap=mip_gap,
        verbose=verbose,
    )
    return solver.solve()
