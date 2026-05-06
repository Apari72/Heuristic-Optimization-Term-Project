"""Static configuration for the Multi-Objective Diet Optimization Problem.

All tunable parameters live here so the rest of the codebase has no magic numbers.
Values are derived from the handout (Term Project Handout - MODP) and from
empirical inspection of diet.sql (see report/discrepancies for details).
"""

from pathlib import Path

# ----- Paths --------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_OUTPUT_DIR = RESULTS_DIR / "csv_outputs"
PLOTS_DIR = RESULTS_DIR / "plots"

SQL_DUMP_PATH = DATA_DIR / "diet.sql"
SQLITE_PATH = DATA_DIR / "diet.db"

# ----- Database -----------------------------------------------------------
# 5 mandatory nutrient ids in the `nutrients` table (verified against diet.sql)
NUTRIENT_IDS = {
    "Energy": 5,
    "Protein": 15,
    "Carbohydrate": 8,
    "Fiber": 4,
    "Sodium": 17,
}
NUTRIENT_ID_LIST = [5, 15, 8, 4, 17]
NUTRIENT_NAMES = {5: "Energy", 15: "Protein", 8: "Carbohydrate", 4: "Fiber", 17: "Sodium"}

# Two users defined by the handout
USER_IDS = [1, 2]

# ----- Decoder / DRI tolerance bounds (handout p.4) -----------------------
RUL_TOLERANCE = 1.15   # allow 15% over upper limit
RLL_TOLERANCE = 0.90   # allow 10% under lower limit
BREAKFAST_SHARE = 0.35 # breakfast covers 35% of daily DRI

# ----- Chromosome split: which food groups belong to "breakfast" ---------
# The handout shows ~94 breakfast / 311 lunch+dinner. Using these 12 groups we
# get exactly 96 breakfast foods (verified by counting foods.foodGroupId).
# Groups picked because they are typical Turkish kahvalti items: dairy, jams,
# honey, pancakes, olives, bakery, beverages (tea/coffee/juice), cereals,
# fruits, light appetizers, and the two chicken-breakfast products
# (salami/sausage). Vegetarian penalty handles those for User 2.
BREAKFAST_GROUPS = {1, 2, 4, 5, 7, 8, 11, 13, 14, 20, 22, 27}

# ----- Penalty function (handout p.4) ------------------------------------
PENALTY_LAMBDA = 1.0          # global penalty weight
PENALTY_LOW_WEIGHT = 0.7      # under-nutrition weight
PENALTY_HIGH_WEIGHT = 0.3     # over-nutrition weight
DIVERSITY_ALPHA = 0.5         # Option B: alpha / max(1, distinct_groups)
FORBIDDEN_PENALTY = 1e6       # cost added per forbidden food selected
DIVERSITY_HARD_MIN_GROUPS = 4 # Option C: enforce >= 4 distinct groups

# ----- Vegetarian detection ----------------------------------------------
# Conventional meat groups, used only as a sanity check when reporting.
# Real vegetarian decision is data-driven: groups whose mean per-user
# preference is below VEG_GROUP_THRESHOLD are flagged as forbidden.
MEAT_GROUPS_HINT = {2, 3, 15, 23, 28}   # Chicken, Meat, Chicken+Turkey dishes, Fish, Meat dishes
VEG_GROUP_THRESHOLD = 0.0  # mean preference <= 0 over the group => avoid

# ----- Algorithm parameters (handout p.5-6) ------------------------------
POP_SIZE = 100
N_GENERATIONS = 200
N_SEEDS = 10
P_CROSSOVER = 0.9            # p_c
# p_mutation = 1/n is computed per chromosome part inside the operator

# Calibration pass for hypervolume reference point
CALIBRATION_POP = 50
CALIBRATION_GEN = 50
HV_REF_MARGIN = 1.10         # worst observed * 1.10 (handout p.7)

# ----- Objective configuration -------------------------------------------
# We solve the 3-objective MODP: preference (MAX) + cost (MIN) + co2 (MIN).
# pymoo minimises, so preference is negated before being returned to pymoo.
OBJECTIVES = ["preference", "cost", "co2"]
OBJECTIVE_DIRECTIONS = {"preference": "max", "cost": "min", "co2": "min"}
