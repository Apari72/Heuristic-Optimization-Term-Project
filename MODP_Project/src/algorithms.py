"""MOEA wrappers (pymoo) and custom permutation operators.

Per the handout (p.6) we use a library for the algorithm itself but keep
the chromosome representation, decoding, and penalty as our own code
(see src/problem.py).

Encoding of the chromosome inside pymoo
---------------------------------------
The chromosome is two independent permutations: one of `n_b` breakfast food
ids, one of `n_l` lunch+dinner food ids. We pack them into a single 1-D
integer array of length `n_b + n_l = 405`:
    [b_0, b_1, ..., b_{n_b-1} | l_0, l_1, ..., l_{n_l-1}]
The custom OX crossover and swap mutation operate on each half
independently so the permutation property is preserved on both sides.

Library choice (justified in the report)
----------------------------------------
We use pymoo. Same library for NSGA-II and NSGA-III ensures comparisons
are fair (same selection bookkeeping, same termination, same logging).
The library's value is in algorithm machinery; the problem-specific parts
(chromosome, decoder, penalty, operators) are still ours.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util.ref_dirs import get_reference_directions

from config import N_GENERATIONS, P_CROSSOVER, POP_SIZE
from src.diversity import DiversityMode
from src.problem import (
    Chromosome,
    UserContext,
    decode,
    compute_penalty,
    evaluate,
)


# ==========================================================================
# pymoo Problem wrapping our decoder + penalty
# ==========================================================================

class MODPProblem(Problem):
    """3-objective MIN problem: [-pref + R, cost + R, co2 + R]."""

    def __init__(self, ctx: UserContext, diversity_mode: DiversityMode):
        n_b = ctx.n_breakfast()
        n_l = ctx.n_lunch_dinner()
        super().__init__(
            n_var=n_b + n_l,
            n_obj=3,
            n_ieq_constr=0,
            xl=0,        # placeholders -- pymoo doesn't enforce them on perms
            xu=10**9,
            type_var=int,
        )
        self.ctx = ctx
        self.diversity_mode = diversity_mode
        self.n_b = n_b
        self.n_l = n_l

    def _row_to_chromosome(self, row: np.ndarray) -> Chromosome:
        return Chromosome(
            breakfast_perm=[int(v) for v in row[:self.n_b]],
            lunch_dinner_perm=[int(v) for v in row[self.n_b:]],
        )

    def _evaluate(self, X, out, *args, **kwargs):
        F = np.empty((X.shape[0], 3), dtype=float)
        for i in range(X.shape[0]):
            chrom = self._row_to_chromosome(X[i])
            objs, _decoded, _R = evaluate(chrom, self.ctx,
                                          diversity_mode=self.diversity_mode)
            F[i, 0] = objs[0]   # -preference + R
            F[i, 1] = objs[1]   # cost + R
            F[i, 2] = objs[2]   # co2 + R
        out["F"] = F


# ==========================================================================
# Custom operators: sampling, OX crossover, swap mutation
# ==========================================================================

def _kwargs_rng(kwargs) -> np.random.Generator:
    """Pull pymoo's `random_state` out of kwargs and return a `Generator`.
    pymoo 0.6 passes a numpy `RandomState` instance; we wrap it in a
    Generator wrapper so we can use the modern API consistently."""
    rs = kwargs.get("random_state")
    if rs is None:
        return np.random.default_rng()
    if isinstance(rs, np.random.Generator):
        return rs
    if isinstance(rs, np.random.RandomState):
        # Reuse its bit generator so seeded determinism is preserved.
        return np.random.default_rng(rs.randint(0, 2**31 - 1))
    return np.random.default_rng()


class PermutationSampling(Sampling):
    """Random initialisation: independent shuffles on each chromosome part."""

    def _do(self, problem: MODPProblem, n_samples: int, **kwargs):
        rng = _kwargs_rng(kwargs)
        bp_pool = np.array(problem.ctx.breakfast_food_ids, dtype=int)
        lp_pool = np.array(problem.ctx.lunch_dinner_food_ids, dtype=int)
        X = np.empty((n_samples, problem.n_var), dtype=int)
        for i in range(n_samples):
            b = bp_pool.copy()
            rng.shuffle(b)
            l = lp_pool.copy()
            rng.shuffle(l)
            X[i, :problem.n_b] = b
            X[i, problem.n_b:] = l
        return X


def _ox_one(parent1: np.ndarray,
            parent2: np.ndarray,
            rng: np.random.Generator) -> np.ndarray:
    """Order Crossover (OX) on a single permutation. Both parents must
    contain the same set of values; output is a valid permutation."""
    n = len(parent1)
    if n < 2:
        return parent1.copy()
    i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
    if i == j:
        j = min(n - 1, i + 1)
    child = np.full(n, -1, dtype=parent1.dtype)
    child[i:j + 1] = parent1[i:j + 1]
    in_child = set(int(v) for v in child[i:j + 1])
    fill_pos = (j + 1) % n
    for k in range(n):
        src_idx = (j + 1 + k) % n
        val = int(parent2[src_idx])
        if val in in_child:
            continue
        child[fill_pos] = val
        in_child.add(val)
        fill_pos = (fill_pos + 1) % n
    return child


class OXCrossover(Crossover):
    """OX applied independently to the breakfast half and the lunch+dinner
    half. With probability `prob` the offspring inherits crossover; with
    probability 1-prob it copies the parent unchanged. Two parents in,
    two children out."""

    def __init__(self, prob: float = P_CROSSOVER):
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)

    def _do(self, problem: MODPProblem, X, **kwargs):
        rng = _kwargs_rng(kwargs)
        prob = float(self.prob.value if hasattr(self.prob, "value") else self.prob)
        # X shape: (n_parents=2, n_matings, n_var)
        _, n_matings, n_var = X.shape
        Y = np.empty_like(X)
        n_b = problem.n_b
        for m in range(n_matings):
            p1 = X[0, m]
            p2 = X[1, m]
            if rng.random() < prob:
                c1_b = _ox_one(p1[:n_b], p2[:n_b], rng)
                c2_b = _ox_one(p2[:n_b], p1[:n_b], rng)
                c1_l = _ox_one(p1[n_b:], p2[n_b:], rng)
                c2_l = _ox_one(p2[n_b:], p1[n_b:], rng)
                Y[0, m] = np.concatenate([c1_b, c1_l])
                Y[1, m] = np.concatenate([c2_b, c2_l])
            else:
                Y[0, m] = p1
                Y[1, m] = p2
        return Y


class SwapMutation(Mutation):
    """Per-part swap mutation. Each gene is selected with probability 1/n
    (n = part length); selected genes are swapped with a random other
    position in the same part."""

    def _do(self, problem: MODPProblem, X, **kwargs):
        rng = _kwargs_rng(kwargs)
        n_b = problem.n_b
        n_l = problem.n_l
        Y = X.copy()
        p_b = 1.0 / max(n_b, 1)
        p_l = 1.0 / max(n_l, 1)
        for i in range(Y.shape[0]):
            # Breakfast part
            for k in range(n_b):
                if rng.random() < p_b:
                    j = int(rng.integers(0, n_b))
                    Y[i, k], Y[i, j] = Y[i, j], Y[i, k]
            # Lunch+dinner part
            for k in range(n_l):
                if rng.random() < p_l:
                    j = int(rng.integers(0, n_l))
                    a = n_b + k
                    b = n_b + j
                    Y[i, a], Y[i, b] = Y[i, b], Y[i, a]
        return Y


# ==========================================================================
# Algorithm builders
# ==========================================================================

def _binary_tournament(pop, P, **kwargs):
    """Binary tournament on rank then crowding distance (NSGA-II convention)."""
    S = np.empty(P.shape[0], dtype=int)
    for i in range(P.shape[0]):
        a, b = P[i, 0], P[i, 1]
        a_rank = pop[a].get("rank")
        b_rank = pop[b].get("rank")
        if a_rank is None or b_rank is None:
            S[i] = a if np.random.random() < 0.5 else b
            continue
        if a_rank < b_rank:
            S[i] = a
        elif b_rank < a_rank:
            S[i] = b
        else:
            a_cd = pop[a].get("crowding") or 0.0
            b_cd = pop[b].get("crowding") or 0.0
            S[i] = a if a_cd > b_cd else b
    return S


def build_nsga2(pop_size: int = POP_SIZE) -> NSGA2:
    return NSGA2(
        pop_size=pop_size,
        sampling=PermutationSampling(),
        crossover=OXCrossover(prob=P_CROSSOVER),
        mutation=SwapMutation(prob=1.0),  # selection prob handled per-gene
        selection=TournamentSelection(func_comp=_binary_tournament,
                                      pressure=2),
        eliminate_duplicates=False,  # permutations rarely identical; skip the cost
    )


def build_nsga3(pop_size: int = POP_SIZE, n_partitions: int = 12) -> NSGA3:
    """NSGA-III needs structured reference directions on the unit simplex.
    With n_obj=3 and `n_partitions=12` we get 91 reference directions, a
    common default that produces good coverage at moderate cost."""
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=n_partitions)
    return NSGA3(
        ref_dirs=ref_dirs,
        pop_size=pop_size,
        sampling=PermutationSampling(),
        crossover=OXCrossover(prob=P_CROSSOVER),
        mutation=SwapMutation(prob=1.0),
        eliminate_duplicates=False,
    )


def build_algorithm(name: str, pop_size: int = POP_SIZE):
    name = name.lower()
    if name == "nsga2":
        return build_nsga2(pop_size=pop_size)
    if name == "nsga3":
        return build_nsga3(pop_size=pop_size)
    raise ValueError(f"unknown algorithm '{name}'")


# ==========================================================================
# Smoke test: short run on user 1
# ==========================================================================

def _smoke_test() -> None:
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from src.database import Database
    from src.problem import build_user_context

    db = Database()
    ctx = build_user_context(db, user_id=1)
    problem = MODPProblem(ctx, diversity_mode=DiversityMode.PENALTY)

    for algo_name in ("nsga2", "nsga3"):
        algo = build_algorithm(algo_name, pop_size=40)
        res = minimize(problem, algo, get_termination("n_gen", 20),
                       seed=42, verbose=False)
        print(f"{algo_name}: F.shape={res.F.shape if res.F is not None else None}, "
              f"n_solutions={0 if res.F is None else res.F.shape[0]}")
        if res.F is not None:
            print(f"  best -pref: {res.F[:, 0].min():.2f} | "
                  f"best cost: {res.F[:, 1].min():.2f} | "
                  f"best co2:  {res.F[:, 2].min():.2f}")
    db.close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    _smoke_test()
