"""Problem model + chromosome representation + decoder + penalty.

Per the handout (p.7), the chromosome representation, decoder, and penalty
function MUST be our own code. This file implements all three.

Pipeline:
    UserContext         -> per-user data (DRI bounds, preferences, forbidden)
    Chromosome          -> two permutations (breakfast / lunch+dinner)
    decode(chromosome)  -> DecodedMenu with selected foods and totals
    penalty(decoded)    -> scalar R added to fitness

Three objectives are returned by `evaluate(...)` in pymoo's MIN convention:
    [-preference, cost, co2]
preference is negated because pymoo minimises and the handout marks
preference as MAX.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import sys
from pathlib import Path
from config import (
    BREAKFAST_GROUPS,
    BREAKFAST_SHARE,
    DIVERSITY_ALPHA,
    DIVERSITY_HARD_MIN_GROUPS,
    FORBIDDEN_PENALTY,
    MEAT_GROUPS_HINT,
    NUTRIENT_ID_LIST,
    NUTRIENT_NAMES,
    PENALTY_HIGH_WEIGHT,
    PENALTY_LAMBDA,
    PENALTY_LOW_WEIGHT,
    RLL_TOLERANCE,
    RUL_TOLERANCE,
    VEG_GROUP_THRESHOLD,
)
from src.database import Database, Food, User
from src.diversity import DiversityMode, diversity_penalty


# ==========================================================================
# Problem context per user
# ==========================================================================

@dataclass
class UserContext:
    """Everything we need to decode and evaluate a chromosome for one user."""
    user: User
    foods: List[Food]
    food_by_id: Dict[int, Food]
    food_nutrients: Dict[int, Dict[int, float]]  # {food_id: {nutrient_id: q}}
    dri: Dict[int, Tuple[float, float]]          # {nutrient_id: (RLL, RUL)}
    preferences: Dict[int, float]                # final per-food preference
    forbidden_food_ids: Set[int]                 # selecting these triggers FORBIDDEN_PENALTY
    breakfast_food_ids: List[int]                # ordered list, used for chromosome layout
    lunch_dinner_food_ids: List[int]
    is_vegetarian: bool
    forbidden_groups: Set[int]                   # data-derived (not hardcoded)
    notes: List[str] = field(default_factory=list)  # human-readable detection log

    def n_breakfast(self) -> int:
        return len(self.breakfast_food_ids)

    def n_lunch_dinner(self) -> int:
        return len(self.lunch_dinner_food_ids)


def _resolve_preferences(user_id: int,
                         foods: List[Food],
                         user_pref_rows: Dict[int, float]) -> Dict[int, float]:
    """Per food: prefer user_foods.preference; otherwise fall back to
    foods.preference for User 1 and foods.preference2 for User 2 (the
    handout uses these dual columns to seed two synthetic users)."""
    out: Dict[int, float] = {}
    use_pref2 = (user_id == 2)
    for f in foods:
        if f.id in user_pref_rows:
            out[f.id] = user_pref_rows[f.id]
        else:
            out[f.id] = f.preference2_default if use_pref2 else f.preference_default
    return out


def _detect_forbidden_groups(prefs: Dict[int, float],
                             foods: List[Food],
                             threshold: float = VEG_GROUP_THRESHOLD) -> Tuple[Set[int], Dict[int, float]]:
    """Compute the mean preference per food group; flag groups whose mean
    is <= threshold as forbidden for this user. We use the mean (not the
    presence of any -1) so a single dislike doesn't disqualify a group."""
    by_group: Dict[int, List[float]] = {}
    for f in foods:
        by_group.setdefault(f.food_group_id, []).append(prefs[f.id])
    means = {g: sum(v) / len(v) for g, v in by_group.items()}
    forbidden = {g for g, m in means.items() if m <= threshold}
    return forbidden, means


def build_user_context(db: Database, user_id: int) -> UserContext:
    user = db.get_user(user_id)
    foods = db.get_foods()
    food_by_id = {f.id: f for f in foods}
    food_nutrients = db.get_food_nutrients()
    dri = db.get_dri_for_user(user)

    user_pref_rows = db.get_user_preferences(user_id)
    prefs = _resolve_preferences(user_id, foods, user_pref_rows)

    forbidden_groups, group_means = _detect_forbidden_groups(prefs, foods)
    forbidden_food_ids = {f.id for f in foods
                          if f.food_group_id in forbidden_groups
                          or prefs[f.id] <= -1}

    is_vegetarian = bool(forbidden_groups & MEAT_GROUPS_HINT)

    breakfast_ids = sorted(f.id for f in foods if f.food_group_id in BREAKFAST_GROUPS)
    lunch_dinner_ids = sorted(f.id for f in foods if f.food_group_id not in BREAKFAST_GROUPS)

    notes = [
        f"User {user.id} ({user.name}, {user.age}, {user.gender})",
        f"  preferences resolved for {len(prefs)} foods "
        f"(user_foods overrides: {len(user_pref_rows)})",
        f"  forbidden groups (mean pref <= {VEG_GROUP_THRESHOLD}): "
        f"{sorted(forbidden_groups)}",
        f"  forbidden food count: {len(forbidden_food_ids)}",
        f"  vegetarian flag: {is_vegetarian} "
        f"(meat-group hint = {sorted(MEAT_GROUPS_HINT)})",
        f"  breakfast pool size: {len(breakfast_ids)}, "
        f"lunch+dinner pool size: {len(lunch_dinner_ids)}",
    ]

    return UserContext(
        user=user,
        foods=foods,
        food_by_id=food_by_id,
        food_nutrients=food_nutrients,
        dri=dri,
        preferences=prefs,
        forbidden_food_ids=forbidden_food_ids,
        breakfast_food_ids=breakfast_ids,
        lunch_dinner_food_ids=lunch_dinner_ids,
        is_vegetarian=is_vegetarian,
        forbidden_groups=forbidden_groups,
        notes=notes,
    )


# ==========================================================================
# Chromosome
# ==========================================================================

@dataclass
class Chromosome:
    """A daily-menu candidate. Stored as two independent permutations of
    food ids -- one over the breakfast pool, one over the lunch+dinner
    pool. Crossover and mutation operate on each part independently."""
    breakfast_perm: List[int]
    lunch_dinner_perm: List[int]

    def copy(self) -> "Chromosome":
        return Chromosome(list(self.breakfast_perm), list(self.lunch_dinner_perm))


def random_chromosome(ctx: UserContext, rng: random.Random) -> Chromosome:
    bp = list(ctx.breakfast_food_ids)
    lp = list(ctx.lunch_dinner_food_ids)
    rng.shuffle(bp)
    rng.shuffle(lp)
    return Chromosome(bp, lp)


# ==========================================================================
# Decoder (genotype -> phenotype)
# ==========================================================================

@dataclass
class DecodedMenu:
    """Phenotype: the actual selected foods and the bookkeeping needed to
    score them."""
    selected_food_ids: List[int]
    breakfast_food_ids: List[int]
    lunch_dinner_food_ids: List[int]
    nutrient_totals: Dict[int, float]
    distinct_groups: int
    forbidden_count: int
    # Aggregated objectives (raw, before penalty)
    total_preference: float
    total_cost: float
    total_prep_cook: float
    total_co2: float


def decode(chrom: Chromosome,
           ctx: UserContext,
           diversity_mode: DiversityMode = DiversityMode.PENALTY) -> DecodedMenu:
    """Greedy left-to-right decoder per handout p.3-4.

    Breakfast loop: track Energy and Protein only, target 35% of daily DRI.
        - tentatively add gene; skip if it pushes either nutrient above
          RUL_b * 1.15 (where RUL_b = RUL * BREAKFAST_SHARE).
        - stop adding once both reach RLL_b * 0.90.

    Lunch+dinner loop: carry over breakfast totals, track all 5 nutrients.
        - skip if adding pushes any of the 5 above RUL * 1.15.
        - stop once all 5 reach RLL * 0.90.

    `diversity_mode == HARD` enforces Option C: once 4 distinct groups are
    in the menu, further foods are skipped unless they introduce a new
    food group, until lower bounds force inclusion.
    """
    energy_id = 5
    protein_id = 15

    # Effective lower/upper bounds (handout p.4)
    rll_full = {nid: rll * RLL_TOLERANCE for nid, (rll, _) in ctx.dri.items()}
    rul_full = {nid: rul * RUL_TOLERANCE for nid, (_, rul) in ctx.dri.items()}
    rll_b = {energy_id: ctx.dri[energy_id][0] * BREAKFAST_SHARE * RLL_TOLERANCE,
             protein_id: ctx.dri[protein_id][0] * BREAKFAST_SHARE * RLL_TOLERANCE}
    rul_b = {energy_id: ctx.dri[energy_id][1] * BREAKFAST_SHARE * RUL_TOLERANCE,
             protein_id: ctx.dri[protein_id][1] * BREAKFAST_SHARE * RUL_TOLERANCE}

    totals: Dict[int, float] = {nid: 0.0 for nid in NUTRIENT_ID_LIST}
    selected_breakfast: List[int] = []
    selected_lunch: List[int] = []
    distinct_groups: Set[int] = set()
    forbidden_count = 0

    nutrients_of = ctx.food_nutrients
    food_by_id = ctx.food_by_id

    # ---------- BREAKFAST PHASE ----------
    for fid in chrom.breakfast_perm:
        already_below_rll = (totals[energy_id] >= rll_b[energy_id]
                             and totals[protein_id] >= rll_b[protein_id])
        if already_below_rll:
            break
        nq = nutrients_of.get(fid, {})
        prospective_e = totals[energy_id] + nq.get(energy_id, 0.0)
        prospective_p = totals[protein_id] + nq.get(protein_id, 0.0)
        if prospective_e > rul_b[energy_id] or prospective_p > rul_b[protein_id]:
            continue
        # Hard diversity constraint (Option C): once we have 4 groups in the
        # whole menu, skip foods that don't introduce a new group, unless
        # we still need them to hit RLL.
        if (diversity_mode == DiversityMode.HARD
                and len(distinct_groups) >= DIVERSITY_HARD_MIN_GROUPS
                and food_by_id[fid].food_group_id in distinct_groups):
            continue
        # Accept
        for nid in NUTRIENT_ID_LIST:
            totals[nid] += nq.get(nid, 0.0)
        selected_breakfast.append(fid)
        distinct_groups.add(food_by_id[fid].food_group_id)
        if fid in ctx.forbidden_food_ids:
            forbidden_count += 1

    # ---------- LUNCH + DINNER PHASE ----------
    for fid in chrom.lunch_dinner_perm:
        if all(totals[nid] >= rll_full[nid] for nid in NUTRIENT_ID_LIST):
            break
        nq = nutrients_of.get(fid, {})
        # All 5 nutrients must stay <= RUL * 1.15 after adding
        ok = True
        for nid in NUTRIENT_ID_LIST:
            if totals[nid] + nq.get(nid, 0.0) > rul_full[nid]:
                ok = False
                break
        if not ok:
            continue
        if (diversity_mode == DiversityMode.HARD
                and len(distinct_groups) >= DIVERSITY_HARD_MIN_GROUPS
                and food_by_id[fid].food_group_id in distinct_groups):
            # Allow it only if we still need this food's nutrients to
            # reach RLL on at least one nutrient.
            still_needed = any(totals[nid] < rll_full[nid] and nq.get(nid, 0.0) > 0
                               for nid in NUTRIENT_ID_LIST)
            if not still_needed:
                continue
        for nid in NUTRIENT_ID_LIST:
            totals[nid] += nq.get(nid, 0.0)
        selected_lunch.append(fid)
        distinct_groups.add(food_by_id[fid].food_group_id)
        if fid in ctx.forbidden_food_ids:
            forbidden_count += 1

    # ---------- AGGREGATE OBJECTIVES ----------
    selected = selected_breakfast + selected_lunch
    total_pref = sum(ctx.preferences[fid] for fid in selected)
    total_cost = sum(food_by_id[fid].cost for fid in selected)
    total_prep_cook = sum(food_by_id[fid].prep_time + food_by_id[fid].cook_time
                          for fid in selected)
    total_co2 = sum(food_by_id[fid].co2 for fid in selected)

    return DecodedMenu(
        selected_food_ids=selected,
        breakfast_food_ids=selected_breakfast,
        lunch_dinner_food_ids=selected_lunch,
        nutrient_totals=totals,
        distinct_groups=len(distinct_groups),
        forbidden_count=forbidden_count,
        total_preference=total_pref,
        total_cost=total_cost,
        total_prep_cook=total_prep_cook,
        total_co2=total_co2,
    )


# ==========================================================================
# Penalty function (handout p.4 + diversity option B)
# ==========================================================================

def compute_penalty(decoded: DecodedMenu,
                    ctx: UserContext,
                    diversity_mode: DiversityMode = DiversityMode.PENALTY,
                    lambda_: float = PENALTY_LAMBDA,
                    alpha: float = DIVERSITY_ALPHA) -> float:
    """Scalar R per handout p.4:
        viol_low_j  = max(0, RLL_j - v_j) / (RUL_j - RLL_j)
        viol_high_j = max(0, v_j - RUL_j) / (RUL_j - RLL_j)
        R = 0.7 * sum(viol_low) + 0.3 * sum(viol_high)
    Plus our diversity term (Option B) and forbidden-food term.
    The returned scalar is added to MIN objectives and subtracted from MAX.
    """
    R_low = 0.0
    R_high = 0.0
    for nid, (rll, rul) in ctx.dri.items():
        v = decoded.nutrient_totals.get(nid, 0.0)
        denom = max(rul - rll, 1e-9)
        R_low += max(0.0, rll - v) / denom
        R_high += max(0.0, v - rul) / denom
    R = PENALTY_LOW_WEIGHT * R_low + PENALTY_HIGH_WEIGHT * R_high

    if diversity_mode == DiversityMode.PENALTY:
        R += diversity_penalty(decoded.distinct_groups, alpha=alpha)
    # In HARD mode the decoder already enforces it, so no extra term.

    R += FORBIDDEN_PENALTY * decoded.forbidden_count
    return lambda_ * R


# ==========================================================================
# Combined objective evaluator (the bridge to pymoo's MIN convention)
# ==========================================================================

def evaluate(chrom: Chromosome,
             ctx: UserContext,
             diversity_mode: DiversityMode = DiversityMode.PENALTY
             ) -> Tuple[List[float], DecodedMenu, float]:
    """Return (objective_vector_for_min, decoded_menu, penalty_R).

    objective_vector_for_min has 3 entries in this order:
        [ -(preference - R),    # preference is MAX, negate for MIN
            cost + R,
            co2  + R ]
    """
    decoded = decode(chrom, ctx, diversity_mode=diversity_mode)
    R = compute_penalty(decoded, ctx, diversity_mode=diversity_mode)

    f_pref_min = -(decoded.total_preference - R)
    f_cost_min = decoded.total_cost + R
    f_co2_min = decoded.total_co2 + R
    return [f_pref_min, f_cost_min, f_co2_min], decoded, R


# ==========================================================================
# Smoke test
# ==========================================================================

def _smoke_test() -> None:
    db = Database()
    rng = random.Random(42)
    for uid in (1, 2):
        ctx = build_user_context(db, uid)
        for line in ctx.notes:
            print(line)
        c = random_chromosome(ctx, rng)
        for mode in (DiversityMode.OFF, DiversityMode.PENALTY, DiversityMode.HARD):
            objs, dec, R = evaluate(c, ctx, diversity_mode=mode)
            print(f"  mode={mode.value:8s} | "
                  f"selected={len(dec.selected_food_ids):2d} "
                  f"groups={dec.distinct_groups} "
                  f"forbidden={dec.forbidden_count} "
                  f"pref={dec.total_preference:6.1f} "
                  f"cost={dec.total_cost:6.2f} "
                  f"co2={dec.total_co2:5.1f} "
                  f"R={R:8.3f}")
            for nid in NUTRIENT_ID_LIST:
                v = dec.nutrient_totals[nid]
                rll, rul = ctx.dri[nid]
                in_band = "OK " if rll <= v <= rul else "OUT"
                print(f"      {NUTRIENT_NAMES[nid]:13s} "
                      f"v={v:9.2f}  RLL={rll:7.1f}  RUL={rul:7.1f}  {in_band}")
        print()
    db.close()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    _smoke_test()
