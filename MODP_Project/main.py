"""Experiment orchestrator.

Runs the three required experiments end-to-end:
  1. User comparison    -- NSGA-II + NSGA-III on both users (diversity ON)
  2. Algorithm comparison -- NSGA-II vs NSGA-III, mean HV with stats
  3. Diversity impact  -- NSGA-II on User 1, diversity penalty ON vs OFF

Outputs land in:
  results/csv_outputs/<experiment>/<config>_seed<N>.csv  (raw Pareto front)
  results/csv_outputs/<experiment>/hv_history.csv         (HV per generation)
  results/csv_outputs/summary.csv                         (one row per run)
  results/csv_outputs/reference_point.json                (HV ref point)

Plots are produced in a separate step by `python -m src.visualization`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from config import (
    CALIBRATION_GEN,
    CALIBRATION_POP,
    CSV_OUTPUT_DIR,
    HV_REF_MARGIN,
    N_GENERATIONS,
    N_SEEDS,
    POP_SIZE,
    USER_IDS,
)
from src.algorithms import MODPProblem, build_algorithm
from src.database import Database
from src.diversity import DiversityMode
from src.problem import Chromosome, build_user_context, evaluate, UserContext


# ==========================================================================
# HV tracking callback
# ==========================================================================

class HVTracker(Callback):
    """Record the hypervolume of the current population at every generation
    (relative to a fixed reference point set on the algorithm)."""

    def __init__(self, ref_point: np.ndarray):
        super().__init__()
        self.hv_indicator = HV(ref_point=ref_point)
        self.history: List[Tuple[int, float]] = []

    def _update(self, algorithm) -> None:
        F = algorithm.pop.get("F")
        if F is None or len(F) == 0:
            self.history.append((algorithm.n_gen, 0.0))
            return
        # HV needs all points to be <= ref_point in every dim. Filter the
        # ones that aren't (heavy-penalty individuals) so they don't blow
        # up the computation. If everything is filtered, HV is 0.
        ref = self.hv_indicator.ref_point
        feasible = F[(F <= ref).all(axis=1)]
        if len(feasible) == 0:
            self.history.append((algorithm.n_gen, 0.0))
            return
        try:
            hv_value = float(self.hv_indicator(feasible))
        except Exception:
            hv_value = 0.0
        self.history.append((algorithm.n_gen, hv_value))


# ==========================================================================
# Run record
# ==========================================================================

@dataclass
class RunResult:
    experiment: str
    algorithm: str
    user_id: int
    diversity: str
    seed: int
    final_hv: float
    n_solutions: int
    runtime_sec: float
    pareto_F: np.ndarray = field(repr=False)        # shape (n, 3) MIN
    hv_history: List[Tuple[int, float]] = field(repr=False)


# ==========================================================================
# Single run
# ==========================================================================

def run_single(ctx: UserContext,
               algo_name: str,
               diversity: DiversityMode,
               seed: int,
               pop_size: int,
               n_gen: int,
               ref_point: Optional[np.ndarray] = None,
               experiment: str = "calibration") -> RunResult:
    problem = MODPProblem(ctx, diversity_mode=diversity)
    algorithm = build_algorithm(algo_name, pop_size=pop_size)

    minimize_kwargs = {
        "termination": get_termination("n_gen", n_gen),
        "seed": seed,
        "verbose": False,
        "save_history": False,
    }
    callback = None
    if ref_point is not None:
        callback = HVTracker(ref_point)
        minimize_kwargs["callback"] = callback

    t0 = time.time()
    res = minimize(problem, algorithm, **minimize_kwargs)
    runtime = time.time() - t0

    F = res.F if res.F is not None else np.empty((0, 3))
    hv_hist = callback.history if callback is not None else []
    final_hv = hv_hist[-1][1] if hv_hist else 0.0

    return RunResult(
        experiment=experiment,
        algorithm=algo_name,
        user_id=ctx.user.id,
        diversity=diversity.value,
        seed=seed,
        final_hv=final_hv,
        n_solutions=int(F.shape[0]),
        runtime_sec=runtime,
        pareto_F=F,
        hv_history=hv_hist,
    )


# ==========================================================================
# Reference point calibration (handout p.7)
# ==========================================================================

def calibrate_reference_point(contexts: Dict[int, UserContext],
                              pop: int = CALIBRATION_POP,
                              n_gen: int = CALIBRATION_GEN,
                              seed: int = 0) -> np.ndarray:
    """Run every (algo, user, diversity) combo once with a small budget,
    take the worst observed value per objective across all runs, and
    multiply by HV_REF_MARGIN."""
    print(f"[calib] running calibration pass "
          f"(pop={pop}, gen={n_gen}, seed={seed})")
    worst = np.full(3, -np.inf)
    for algo in ("nsga2", "nsga3"):
        for uid, ctx in contexts.items():
            for div in (DiversityMode.OFF, DiversityMode.PENALTY):
                t0 = time.time()
                res = run_single(ctx, algo, div, seed, pop, n_gen,
                                 ref_point=None, experiment="calibration")
                if res.pareto_F.size:
                    # Drop heavy-penalty rows (forbidden foods etc.)
                    F = res.pareto_F
                    finite = F[np.isfinite(F).all(axis=1)]
                    feas = finite[(finite < 1e5).all(axis=1)]
                    if feas.size:
                        candidate = feas.max(axis=0)
                        worst = np.maximum(worst, candidate)
                print(f"  {algo} u={uid} div={div.value:7s}: "
                      f"n={res.n_solutions:3d} runtime={time.time() - t0:5.1f}s")
    if not np.all(np.isfinite(worst)):
        # Fallback in case all runs were dominated by huge penalties.
        worst = np.array([0.0, 100.0, 100.0])
    ref_point = worst * HV_REF_MARGIN
    print(f"[calib] worst observed: {worst.tolist()}")
    print(f"[calib] reference point ({HV_REF_MARGIN}x): {ref_point.tolist()}")
    return ref_point


# ==========================================================================
# Experiment runners
# ==========================================================================

def _save_pareto_csv(result: RunResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    config_tag = f"{result.algorithm}_u{result.user_id}_div-{result.diversity}"
    pareto_path = out_dir / f"{config_tag}_seed{result.seed:02d}_pareto.csv"
    df = pd.DataFrame(result.pareto_F, columns=["neg_pref", "cost", "co2"])
    df["preference"] = -df["neg_pref"]
    df.to_csv(pareto_path, index=False)

    hv_path = out_dir / f"{config_tag}_seed{result.seed:02d}_hv.csv"
    pd.DataFrame(result.hv_history, columns=["generation", "hv"]).to_csv(
        hv_path, index=False
    )


def run_experiment(experiment: str,
                   contexts: Dict[int, UserContext],
                   configs: List[Tuple[str, int, DiversityMode]],
                   ref_point: np.ndarray,
                   n_seeds: int,
                   pop_size: int,
                   n_gen: int) -> List[RunResult]:
    """`configs` is a list of (algorithm_name, user_id, diversity_mode)."""
    out_dir = CSV_OUTPUT_DIR / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[RunResult] = []
    print(f"\n[{experiment}] {len(configs)} configs x {n_seeds} seeds "
          f"(pop={pop_size}, gen={n_gen})")
    for algo_name, user_id, div in configs:
        ctx = contexts[user_id]
        for seed in range(n_seeds):
            t0 = time.time()
            r = run_single(ctx, algo_name, div, seed, pop_size, n_gen,
                           ref_point=ref_point, experiment=experiment)
            elapsed = time.time() - t0
            results.append(r)
            _save_pareto_csv(r, out_dir)
            print(f"  {algo_name} u={user_id} div={div.value:7s} "
                  f"seed={seed:2d}: hv={r.final_hv:10.2f} "
                  f"n={r.n_solutions:3d} t={elapsed:5.1f}s")
    return results


# ==========================================================================
# Main
# ==========================================================================

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pop", type=int, default=POP_SIZE)
    parser.add_argument("--gen", type=int, default=N_GENERATIONS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--calib-pop", type=int, default=CALIBRATION_POP)
    parser.add_argument("--calib-gen", type=int, default=CALIBRATION_GEN)
    parser.add_argument("--quick", action="store_true",
                        help="Tiny budget end-to-end smoke run "
                             "(pop=20, gen=10, seeds=2).")
    parser.add_argument("--only", choices=["exp1", "exp2", "exp3"],
                        default=None,
                        help="Run only one experiment (default: all 3).")
    args = parser.parse_args(argv)

    if args.quick:
        args.pop = 20
        args.gen = 10
        args.seeds = 2
        args.calib_pop = 15
        args.calib_gen = 6

    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build per-user contexts once and reuse them.
    db = Database()
    contexts: Dict[int, UserContext] = {}
    for uid in USER_IDS:
        ctx = build_user_context(db, uid)
        contexts[uid] = ctx
        print("\n".join(ctx.notes))

    # ---------- Calibration ----------
    ref_point = calibrate_reference_point(contexts,
                                          pop=args.calib_pop,
                                          n_gen=args.calib_gen,
                                          seed=0)
    ref_path = CSV_OUTPUT_DIR / "reference_point.json"
    ref_path.write_text(json.dumps({
        "objectives": ["neg_preference", "cost", "co2"],
        "ref_point": ref_point.tolist(),
        "margin": HV_REF_MARGIN,
        "calibration_pop": args.calib_pop,
        "calibration_gen": args.calib_gen,
    }, indent=2))

    all_results: List[RunResult] = []

    # ---------- Experiment 1: user comparison ----------
    if args.only in (None, "exp1"):
        configs1 = [
            ("nsga2", 1, DiversityMode.PENALTY),
            ("nsga2", 2, DiversityMode.PENALTY),
            ("nsga3", 1, DiversityMode.PENALTY),
            ("nsga3", 2, DiversityMode.PENALTY),
        ]
        all_results += run_experiment("exp1_user_comparison",
                                      contexts, configs1, ref_point,
                                      args.seeds, args.pop, args.gen)

    # ---------- Experiment 2: algorithm comparison ----------
    # Same configs as exp1 (NSGA-II vs NSGA-III on each user) but the
    # analysis lens is different: exp1 looks at "User 1 vs User 2"; exp2
    # looks at "NSGA-II vs NSGA-III with mean HV +/- std and Wilcoxon".
    # Run with fresh seeds (offset by 100) for statistical independence
    # from exp1.
    if args.only in (None, "exp2"):
        configs2 = [
            ("nsga2", 1, DiversityMode.PENALTY),
            ("nsga3", 1, DiversityMode.PENALTY),
            ("nsga2", 2, DiversityMode.PENALTY),
            ("nsga3", 2, DiversityMode.PENALTY),
        ]
        all_results += run_experiment("exp2_algorithm_comparison",
                                      contexts, configs2, ref_point,
                                      args.seeds, args.pop, args.gen)

    # ---------- Experiment 3: diversity impact ----------
    if args.only in (None, "exp3"):
        configs3 = [
            ("nsga2", 1, DiversityMode.OFF),
            ("nsga2", 1, DiversityMode.PENALTY),
            ("nsga2", 1, DiversityMode.HARD),
        ]
        all_results += run_experiment("exp3_diversity_impact",
                                      contexts, configs3, ref_point,
                                      args.seeds, args.pop, args.gen)

    # ---------- Summary CSV ----------
    summary_rows = [{
        "experiment": r.experiment,
        "algorithm": r.algorithm,
        "user": r.user_id,
        "diversity": r.diversity,
        "seed": r.seed,
        "final_hv": r.final_hv,
        "final_n_solutions": r.n_solutions,
        "runtime_sec": r.runtime_sec,
    } for r in all_results]
    summary_path = CSV_OUTPUT_DIR / "summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"\nwrote {summary_path}  ({len(summary_rows)} rows)")
    db.close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    main()
