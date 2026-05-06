"""Plot generation + statistical analysis.

Reads the CSVs produced by `python main.py` and writes:
  results/plots/<experiment>/<config>_pareto3d.png      (one per config)
  results/plots/<experiment>/<config>_pareto3d.pdf
  results/plots/<experiment>/<exp>_pairwise.png         (overlay 2D plots)
  results/plots/<experiment>/<exp>_hv_convergence.png   (mean +/- std band)
  results/plots/<experiment>/sample_menus.md            (3 representative menus)
  results/plots/exp2_wilcoxon.csv                       (stats table)

Run after `python main.py` has produced the CSVs:
    python -m src.visualization
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless: no GUI required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from scipy.stats import ranksums

from config import (
    CSV_OUTPUT_DIR,
    NUTRIENT_ID_LIST,
    NUTRIENT_NAMES,
    PLOTS_DIR,
    USER_IDS,
)
from src.database import Database
from src.diversity import DiversityMode
from src.problem import (
    Chromosome,
    UserContext,
    build_user_context,
    decode,
)


# ==========================================================================
# CSV discovery
# ==========================================================================

def _list_pareto_files(experiment_dir: Path) -> List[Path]:
    return sorted(experiment_dir.glob("*_pareto.csv"))


def _list_hv_files(experiment_dir: Path) -> List[Path]:
    return sorted(experiment_dir.glob("*_hv.csv"))


def _parse_filename(p: Path) -> Dict[str, str]:
    """`nsga2_u1_div-penalty_seed03_pareto.csv` ->
       {algorithm:nsga2, user:1, diversity:penalty, seed:3}"""
    stem = p.stem.replace("_pareto", "").replace("_hv", "")
    parts = stem.split("_")
    out = {"algorithm": parts[0]}
    for tok in parts[1:]:
        if tok.startswith("u"):
            out["user"] = tok[1:]
        elif tok.startswith("div-"):
            out["diversity"] = tok[len("div-"):]
        elif tok.startswith("seed"):
            out["seed"] = tok[len("seed"):]
    return out


# ==========================================================================
# Pareto plots
# ==========================================================================

_COLORS = {
    "nsga2": "#1f77b4",
    "nsga3": "#d62728",
}


def plot_pareto_3d(df: pd.DataFrame, title: str, out_png: Path,
                   color: str = "#1f77b4") -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(df["preference"], df["cost"], df["co2"],
               c=color, s=18, alpha=0.85, edgecolors="black", linewidths=0.3)
    ax.set_xlabel("Preference (MAX)")
    ax.set_ylabel("Cost (MIN)")
    ax.set_zlabel("CO2 (MIN)")
    ax.set_title(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def plot_pairwise_2d_overlay(rows: List[Tuple[Dict[str, str], pd.DataFrame]],
                             title: str, out_png: Path) -> None:
    """Overlay 2D scatters (pref-vs-cost, pref-vs-co2, cost-vs-co2) with
    per-algorithm colours."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    pairs = [("preference", "cost"), ("preference", "co2"), ("cost", "co2")]
    seen_labels: set = set()
    for ax, (xc, yc) in zip(axes, pairs):
        for meta, df in rows:
            algo = meta.get("algorithm", "?")
            color = _COLORS.get(algo, "#444444")
            label = f"{algo} u={meta.get('user', '?')}"
            ax.scatter(df[xc], df[yc],
                       c=color, s=14, alpha=0.55, edgecolors="none",
                       label=label if label not in seen_labels else None)
            seen_labels.add(label)
        ax.set_xlabel(xc)
        ax.set_ylabel(yc)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


# ==========================================================================
# HV convergence
# ==========================================================================

def plot_hv_convergence(experiment_dir: Path, out_png: Path,
                        title: str) -> None:
    """Group hv csvs by config (algorithm, user, diversity) and plot
    mean +/- std across seeds."""
    hv_files = _list_hv_files(experiment_dir)
    if not hv_files:
        return
    by_config: Dict[Tuple[str, str, str], List[pd.DataFrame]] = {}
    for f in hv_files:
        meta = _parse_filename(f)
        df = pd.read_csv(f)
        key = (meta.get("algorithm", "?"),
               meta.get("user", "?"),
               meta.get("diversity", "?"))
        by_config.setdefault(key, []).append(df)

    fig, ax = plt.subplots(figsize=(8, 5))
    for (algo, user, div), dfs in sorted(by_config.items()):
        # Align by generation (truncate to shortest history if needed).
        min_len = min(len(d) for d in dfs)
        gens = dfs[0]["generation"].iloc[:min_len].values
        stack = np.stack([d["hv"].iloc[:min_len].values for d in dfs])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)
        label = f"{algo} u{user} div={div}"
        line, = ax.plot(gens, mean, label=label, linewidth=1.6)
        ax.fill_between(gens, mean - std, mean + std,
                        alpha=0.15, color=line.get_color())
    ax.set_xlabel("Generation")
    ax.set_ylabel("Hypervolume")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


# ==========================================================================
# Sample-menu reconstruction
# ==========================================================================

def _decode_pareto_row_to_menu(ctx: UserContext,
                               objective_row: pd.Series) -> Optional[Dict]:
    """We only saved objective vectors, not chromosomes. To produce sample-
    menu tables we re-run a short single-seed search and pick the closest
    Pareto solution to the saved row, then decode it."""
    # We don't have the original chromosome stored. Instead, we re-run a
    # short, seeded NSGA-II to get a comparable Pareto front and decode.
    # Practical compromise: this prints a representative menu rather than
    # the exact Pareto solution from the experiment.
    return None  # handled by sample_menus_for_user below


def sample_menus_for_user(db: Database, user_id: int,
                          out_md: Path, n_samples: int = 3,
                          n_gen: int = 80, pop_size: int = 60,
                          seed: int = 42) -> None:
    """Re-run a short NSGA-II search, pick `n_samples` representative
    Pareto solutions (extremes + centroid), and write a markdown table
    listing food names, per-nutrient totals vs DRI, and objectives."""
    from src.algorithms import MODPProblem, build_algorithm
    from src.diversity import DiversityMode
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination

    ctx = build_user_context(db, user_id)
    problem = MODPProblem(ctx, diversity_mode=DiversityMode.PENALTY)
    res = minimize(problem,
                   build_algorithm("nsga2", pop_size=pop_size),
                   get_termination("n_gen", n_gen),
                   seed=seed,
                   verbose=False,
                   save_history=False)
    if res.X is None or res.F is None or res.F.shape[0] == 0:
        return
    X = res.X
    F = res.F
    # Drop heavy-penalty solutions (forbidden foods, big infeasibility)
    mask = (F < 1e5).all(axis=1)
    if mask.any():
        X = X[mask]
        F = F[mask]
    if F.shape[0] == 0:
        return
    # Pick 3 representatives:
    #   1. highest preference         (argmin F[:,0])
    #   2. lowest cost                (argmin F[:,1])
    #   3. lowest co2                 (argmin F[:,2])
    picks = [int(np.argmin(F[:, k])) for k in range(3)]
    # De-duplicate while preserving order
    seen = set()
    unique_picks = []
    for p in picks:
        if p not in seen:
            unique_picks.append(p)
            seen.add(p)
    if len(unique_picks) < n_samples:
        # pad with first non-pick rows
        for i in range(F.shape[0]):
            if i not in seen and len(unique_picks) < n_samples:
                unique_picks.append(i)
                seen.add(i)

    lines = [f"# Sample Pareto menus -- User {user_id} ({ctx.user.name})",
             "",
             f"Generated from a short NSGA-II run (pop={pop_size}, gen={n_gen}, "
             f"seed={seed}, diversity=penalty)."]
    labels = ["max preference", "min cost", "min CO2"]
    for label, idx in zip(labels[:len(unique_picks)], unique_picks):
        chrom = problem._row_to_chromosome(X[idx])
        decoded = decode(chrom, ctx)
        lines.append(f"\n## {label}\n")
        lines.append(f"Preference (MAX): **{decoded.total_preference:.2f}**  "
                     f"|  Cost (MIN): **{decoded.total_cost:.2f}**  "
                     f"|  CO2 (MIN): **{decoded.total_co2:.2f}**  "
                     f"|  prep+cook: {decoded.total_prep_cook:.0f} min  "
                     f"|  distinct groups: {decoded.distinct_groups}")
        lines.append("")
        # Foods table
        lines.append("| # | Food | Group | Pref | Cost | CO2 |")
        lines.append("|---|------|-------|------|------|-----|")
        groups_lookup = db.get_food_groups()
        for k, fid in enumerate(decoded.selected_food_ids, 1):
            f_obj = ctx.food_by_id[fid]
            g_name = groups_lookup.get(f_obj.food_group_id, str(f_obj.food_group_id))
            lines.append(f"| {k} | {f_obj.name} | {g_name} | "
                         f"{ctx.preferences[fid]:.1f} | {f_obj.cost:.2f} | "
                         f"{f_obj.co2:.1f} |")
        # Nutrient table
        lines.append("")
        lines.append("| Nutrient | Total | RLL | RUL | Status |")
        lines.append("|----------|-------|-----|-----|--------|")
        for nid in NUTRIENT_ID_LIST:
            v = decoded.nutrient_totals[nid]
            rll, rul = ctx.dri[nid]
            status = "OK" if rll <= v <= rul else (
                "BELOW" if v < rll else "ABOVE")
            lines.append(f"| {NUTRIENT_NAMES[nid]} | {v:.1f} | {rll:.0f} | "
                         f"{rul:.0f} | {status} |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ==========================================================================
# Wilcoxon rank-sum stats (exp2)
# ==========================================================================

def compute_exp2_stats(summary_csv: Path, out_csv: Path) -> Optional[pd.DataFrame]:
    """For each user: take the per-seed final HV of NSGA-II vs NSGA-III in
    exp2, report mean +/- std for each, and a Wilcoxon rank-sum p-value."""
    if not summary_csv.exists():
        return None
    df = pd.read_csv(summary_csv)
    df = df[df["experiment"] == "exp2_algorithm_comparison"]
    if df.empty:
        return None
    rows = []
    for user_id in sorted(df["user"].unique()):
        sub = df[df["user"] == user_id]
        nsga2 = sub[sub["algorithm"] == "nsga2"]["final_hv"].values
        nsga3 = sub[sub["algorithm"] == "nsga3"]["final_hv"].values
        if len(nsga2) < 2 or len(nsga3) < 2:
            continue
        stat, pval = ranksums(nsga2, nsga3)
        rows.append({
            "user": int(user_id),
            "nsga2_mean": float(nsga2.mean()),
            "nsga2_std": float(nsga2.std(ddof=1)),
            "nsga2_n": int(len(nsga2)),
            "nsga3_mean": float(nsga3.mean()),
            "nsga3_std": float(nsga3.std(ddof=1)),
            "nsga3_n": int(len(nsga3)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(pval),
            "winner": ("nsga2" if nsga2.mean() > nsga3.mean()
                       else "nsga3"),
        })
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


# ==========================================================================
# Driver
# ==========================================================================

def render_experiment(experiment_dir: Path, plots_dir: Path) -> None:
    pareto_files = _list_pareto_files(experiment_dir)
    if not pareto_files:
        print(f"  [{experiment_dir.name}] no pareto csvs, skipping")
        return
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-config 3D Pareto: take the union of all seeds' fronts so the
    #    plot shows the cumulative shape.
    by_config: Dict[Tuple[str, str, str], List[pd.DataFrame]] = {}
    for f in pareto_files:
        meta = _parse_filename(f)
        df = pd.read_csv(f)
        key = (meta.get("algorithm", "?"),
               meta.get("user", "?"),
               meta.get("diversity", "?"))
        by_config.setdefault(key, []).append(df)

    overlay_rows: List[Tuple[Dict[str, str], pd.DataFrame]] = []
    for (algo, user, div), dfs in sorted(by_config.items()):
        all_df = pd.concat(dfs, ignore_index=True)
        title = f"{experiment_dir.name}\n{algo} u={user} div={div}"
        out = plots_dir / f"{algo}_u{user}_div-{div}_pareto3d.png"
        plot_pareto_3d(all_df, title, out, _COLORS.get(algo, "#444444"))
        overlay_rows.append(({"algorithm": algo, "user": user,
                              "diversity": div}, all_df))

    # 2. 2D pairwise overlay
    plot_pairwise_2d_overlay(
        overlay_rows,
        f"{experiment_dir.name} - 2D pairwise Pareto overlay",
        plots_dir / f"{experiment_dir.name}_pairwise.png",
    )

    # 3. HV convergence
    plot_hv_convergence(
        experiment_dir,
        plots_dir / f"{experiment_dir.name}_hv_convergence.png",
        f"{experiment_dir.name} - HV convergence (mean +/- std)",
    )


def main() -> None:
    if not CSV_OUTPUT_DIR.exists():
        print(f"no csvs at {CSV_OUTPUT_DIR}; run `python main.py` first")
        return
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Per-experiment plots
    for exp_dir in sorted(CSV_OUTPUT_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue
        plots_sub = PLOTS_DIR / exp_dir.name
        print(f"plotting {exp_dir.name} -> {plots_sub}")
        render_experiment(exp_dir, plots_sub)

    # Wilcoxon stats from summary.csv
    stats = compute_exp2_stats(
        CSV_OUTPUT_DIR / "summary.csv",
        PLOTS_DIR / "exp2_wilcoxon.csv",
    )
    if stats is not None:
        print("\nexp2 Wilcoxon rank-sum (NSGA-II vs NSGA-III):")
        print(stats.to_string(index=False))

    # Sample-menu reconstructions (one per user)
    print("\ngenerating sample-menu tables...")
    db = Database()
    for uid in USER_IDS:
        out = PLOTS_DIR / f"sample_menus_user{uid}.md"
        sample_menus_for_user(db, uid, out)
        print(f"  wrote {out}")
    db.close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    main()
