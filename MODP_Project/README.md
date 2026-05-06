# MODP -- Multi-Objective Diet Optimization Problem

Term project for **BLM20364E / BLM22332E -- Heuristic Optimization Algorithms**.

We recommend a daily menu (breakfast + lunch + dinner) for two users
(User 1 = non-vegetarian, User 2 = vegetarian) drawn from a 405-item food
database, optimising three objectives jointly with two MOEAs:

- **Preference** -- MAX (mandatory, handout p.2)
- **Cost** -- MIN
- **CO2 footprint** -- MIN

Subject to 5 nutritional bounds (Energy, Protein, Carbohydrate, Fiber,
Sodium) per the user's age + gender DRI.

The chromosome representation, the greedy decoder, and the penalty
function are implemented from scratch (handout p.7 requirement). pymoo
provides only the MOEA machinery (NSGA-II, NSGA-III, ranking, archive).

## Project layout

```
MODP_Project/
  data/                    diet.sql + auto-generated diet.db (SQLite cache)
  results/
    csv_outputs/           per-experiment Pareto fronts, HV histories, summary
    plots/                 PNG / PDF figures + sample-menu tables
  src/
    __init__.py
    database.py            SQL boundary; converts diet.sql -> diet.db on demand
    problem.py             chromosome, decoder, penalty (our code)
    diversity.py           diversity mechanisms (Options B and C)
    algorithms.py          pymoo Problem + NSGA-II/NSGA-III + custom OX, swap
    visualization.py       Pareto plots, HV curves, Wilcoxon, sample menus
  config.py                all tuneable parameters (no magic numbers elsewhere)
  main.py                  orchestrates calibration + 3 experiments
  requirements.txt
  README.md
```

## Quick start

```bash
# 1. Install dependencies (Python 3.10+).
pip install -r requirements.txt

# 2. Run all three experiments end-to-end.
python main.py
# Outputs land in results/csv_outputs/.

# 3. Render figures, sample-menu tables, and Wilcoxon stats.
python -m src.visualization
# Outputs land in results/plots/.
```

The first run converts `data/diet.sql` (MySQL phpMyAdmin dump) into a
SQLite file (`data/diet.db`). Subsequent runs reuse the cache.

### Quick smoke run

If you just want to verify everything is wired up:

```bash
python main.py --quick
```

Uses pop=20, gen=10, 2 seeds, no real statistical power but completes
in under a minute and produces all the same artifact shapes.

### Running a single experiment

```bash
python main.py --only exp1   # user comparison only
python main.py --only exp2   # algorithm comparison only
python main.py --only exp3   # diversity impact only
```

### Module smoke tests

Each `src/*.py` module has a `__main__` block:

```bash
python -m src.database     # check schema, count foods, dump DRI for users
python -m src.problem      # decode + penalty on a random chromosome
python -m src.algorithms   # 20-gen run of NSGA-II and NSGA-III
```

## Default budget

| Knob                    | Value | CLI override     |
|-------------------------|-------|------------------|
| Population size         | 100   | `--pop`          |
| Generations             | 200   | `--gen`          |
| Independent seeds       | 10    | `--seeds`        |
| Calibration pop / gen   | 50/50 | `--calib-pop` / `--calib-gen` |

Total budget at defaults: 4 (exp1) + 4 (exp2) + 3 (exp3) = 11 configs
times 10 seeds = 110 full runs, plus an 8-config calibration pass.
Rough wall-clock: ~15-25 min on a modern laptop.

## Outputs

```
results/csv_outputs/
  reference_point.json                       calibrated HV reference point
  summary.csv                                one row per (experiment, algo, user, div, seed)
  exp1_user_comparison/
    nsga2_u1_div-penalty_seed00_pareto.csv   final Pareto front (negated pref, cost, co2, pref)
    nsga2_u1_div-penalty_seed00_hv.csv       HV per generation
    ...
  exp2_algorithm_comparison/  (same shape)
  exp3_diversity_impact/      (same shape)

results/plots/
  exp1_user_comparison/
    nsga2_u1_div-penalty_pareto3d.png        union of all seeds' fronts
    exp1_user_comparison_pairwise.png        2D pairwise overlay
    exp1_user_comparison_hv_convergence.png  mean +/- std band
  ...
  exp2_wilcoxon.csv                          NSGA-II vs NSGA-III stats per user
  sample_menus_user1.md                      3 representative menus + nutrients
  sample_menus_user2.md
```

## Design choices

- **Database**: SQLite (stdlib only) instead of MySQL. The `database.py`
  module converts `diet.sql` automatically. This keeps reproduction
  zero-config for graders. The `Database` class is the only place SQL
  is touched, so swapping to MariaDB/MySQL is a one-file change.
- **Three objectives** chosen: preference + cost + CO2. We dropped
  preparation+cooking time because in this dataset it correlates strongly
  with cost, contributing little additional Pareto information.
- **Breakfast vs lunch+dinner split**: the chromosome is two independent
  permutations. `BREAKFAST_GROUPS` (config.py) selects 12 food groups
  yielding 100 breakfast / 305 lunch+dinner items (handout illustrates a
  94 / 311 split; our 12-group choice is documented in config.py).
- **Vegetarian detection** is data-driven: per-group mean preference is
  computed from `user_foods`; groups whose mean is non-positive are
  flagged as forbidden for that user. In addition, any individual food
  with `preference == -1` is forbidden. User 2 (Zoely) ends up with 98
  forbidden foods covering all chicken/turkey/meat dishes; User 1
  (Isla) has 0.
- **Penalty** (handout p.4): R = 0.7 * sum(viol_low) + 0.3 * sum(viol_high)
  plus alpha / max(1, distinct_groups) (Option B) plus
  `1e6 * forbidden_count`. lambda = 1.0 by default.
- **Operators**: OX (Order Crossover) per chromosome part with p_c = 0.9;
  swap mutation per chromosome part with p_m = 1/n (per gene per part);
  binary tournament selection on rank then crowding distance.
- **Hypervolume**: calibrated by running every (algo, user, diversity)
  configuration with a small budget; ref point = worst observed * 1.10
  per objective (handout p.7). All real experiments use this same point.

## Schema discrepancies (handout vs actual SQL)

| Topic               | Handout            | Actual diet.sql                        |
|---------------------|--------------------|----------------------------------------|
| `dri` keyed by      | `userId`           | `(nutrient_id, low_age, up_age, gender)` |
| `food_group` count  | 18                 | 29 (id 0..28)                           |
| `food_nutrients` value column | `value`  | `quantity`                             |

We follow the SQL truth in every case and document the deviations.
