"""Database access layer for the MODP project.

The handout specifies a MySQL dump as the data source. To keep the project
self-contained and easy for graders to run, we convert the MySQL dump to
SQLite on first use and read everything through the stdlib `sqlite3` module.
This file is the ONLY place that touches SQL; every other module talks to
the `Database` class through pure-Python methods.

The conversion is intentionally restricted to the specific MySQL syntax
present in `data/diet.sql` (phpMyAdmin export). It is not a general-purpose
MySQL->SQLite converter.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys
from config import (
    DATA_DIR,
    NUTRIENT_ID_LIST,
    SQL_DUMP_PATH,
    SQLITE_PATH,
)


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Food:
    id: int
    name: str
    food_group_id: int
    cost: float
    preference_default: float   # foods.preference (User 1 fallback)
    preference2_default: float  # foods.preference2 (User 2 fallback)
    prep_time: float
    cook_time: float
    co2: float


@dataclass(frozen=True)
class User:
    id: int
    name: str
    age: int
    gender: str  # raw value from DB ('Female', 'Male', ...)


# --------------------------------------------------------------------------
# MySQL -> SQLite conversion
# --------------------------------------------------------------------------

def _mysql_to_sqlite_schema(create_stmt: str) -> str:
    """Translate a single MySQL CREATE TABLE statement to SQLite-compatible
    syntax. Strips backticks, ENGINE/CHARSET/COLLATE clauses, and DEFAULT
    declarations that SQLite parses but does not need typed."""
    s = create_stmt
    s = s.replace("`", "")
    # remove trailing ENGINE=..., CHARSET=..., COLLATE=... (the `;` was
    # already stripped by the statement splitter, so don't require it here)
    s = re.sub(r"\)\s*ENGINE\s*=.*$", ")", s,
               flags=re.IGNORECASE | re.DOTALL)
    # column-level COLLATE / CHARACTER SET clauses
    s = re.sub(r"\bCOLLATE\s+\w+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bCHARACTER\s+SET\s+\w+", "", s, flags=re.IGNORECASE)
    # SQLite uses type affinity, so unknown type names like `varchar` or
    # `date` are accepted as-is. We only need to strip the (N) size
    # annotations that SQLite rejects, e.g. int(11), varchar(50).
    s = re.sub(r"(\w+)\s*\(\s*\d+(\s*,\s*\d+)?\s*\)", r"\1", s)
    return s


def _split_sql_statements(text: str) -> List[str]:
    """Split a SQL script into individual statements. Honors single-quoted
    strings (with '' as escape) so semicolons inside data values are safe."""
    stmts = []
    buf = []
    in_str = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "'" and not (in_str and i + 1 < len(text) and text[i + 1] == "'"):
            in_str = not in_str
            buf.append(ch)
        elif ch == "'" and in_str:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        elif ch == ";" and not in_str:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def build_sqlite_from_mysql(sql_path: Path = SQL_DUMP_PATH,
                            db_path: Path = SQLITE_PATH,
                            verbose: bool = True) -> Path:
    """Convert the phpMyAdmin MySQL dump at `sql_path` to a SQLite file at
    `db_path`. Idempotent: skips the rebuild if the SQLite file already
    exists and is newer than the dump."""
    if db_path.exists() and db_path.stat().st_mtime >= sql_path.stat().st_mtime:
        if verbose:
            print(f"[db] using cached {db_path.name}")
        return db_path

    if verbose:
        print(f"[db] building {db_path.name} from {sql_path.name}...")
    text = sql_path.read_text(encoding="utf-8", errors="replace")

    # Strip comment lines and SET/LOCK/UNLOCK statements which SQLite rejects
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("--"):
            continue
        if stripped.startswith("/*") and stripped.endswith("*/;"):
            continue
        if re.match(r"^(SET|LOCK|UNLOCK|START|COMMIT|/\*)", stripped, re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)

    statements = _split_sql_statements(cleaned)

    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = OFF;")
        cur.execute("PRAGMA journal_mode = MEMORY;")
        for stmt in statements:
            up = stmt.lstrip().upper()
            if up.startswith("CREATE TABLE"):
                stmt = _mysql_to_sqlite_schema(stmt)
            elif up.startswith("INSERT INTO"):
                stmt = stmt.replace("`", "")
            elif up.startswith(("ALTER TABLE", "CREATE INDEX", "DROP TABLE")):
                # skip phpMyAdmin's PRIMARY KEY / AUTO_INCREMENT alters --
                # SQLite tables work fine without them for read-only use
                continue
            else:
                continue
            try:
                cur.execute(stmt)
            except sqlite3.Error as e:
                if verbose:
                    # ascii-safe snippet so we don't trip Windows cp1252 stdout
                    snippet = stmt[:90].replace("\n", " ")
                    snippet_safe = snippet.encode("ascii", "replace").decode("ascii")
                    print(f"  skip ({e}): {snippet_safe}...")
        conn.commit()
    finally:
        conn.close()

    if verbose:
        print(f"[db] wrote {db_path}")
    return db_path


# --------------------------------------------------------------------------
# Database accessor
# --------------------------------------------------------------------------

class Database:
    """Read-only accessor over the SQLite copy of diet.sql."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or SQLITE_PATH
        if not self.db_path.exists():
            build_sqlite_from_mysql(SQL_DUMP_PATH, self.db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------- foods
    def get_foods(self) -> List[Food]:
        rows = self._conn.execute(
            """SELECT id, name, foodGroupId, cost, preference, preference2,
                      preparingTime, cookingTime, co2
               FROM foods ORDER BY id"""
        ).fetchall()
        foods = []
        for r in rows:
            cook = r["cookingTime"] if r["cookingTime"] is not None else 0.0
            foods.append(Food(
                id=int(r["id"]),
                name=str(r["name"]),
                food_group_id=int(r["foodGroupId"]),
                cost=float(r["cost"]),
                preference_default=float(r["preference"]),
                preference2_default=float(r["preference2"]),
                prep_time=float(r["preparingTime"]),
                cook_time=float(cook),
                co2=float(r["co2"]),
            ))
        return foods

    # -------------------------------------------------- food_nutrients
    def get_food_nutrients(self) -> Dict[int, Dict[int, float]]:
        """Return {food_id: {nutrient_id: quantity}} restricted to the 5
        mandatory nutrients defined in config.NUTRIENT_ID_LIST.
        (Note: the schema column is `quantity`, not `value` as the handout
        claims -- another schema discrepancy.)"""
        placeholders = ",".join("?" * len(NUTRIENT_ID_LIST))
        rows = self._conn.execute(
            f"""SELECT foodId, nutrientId, quantity
                FROM food_nutrients
                WHERE nutrientId IN ({placeholders})""",
            NUTRIENT_ID_LIST,
        ).fetchall()
        result: Dict[int, Dict[int, float]] = {}
        for r in rows:
            fid = int(r["foodId"])
            nid = int(r["nutrientId"])
            result.setdefault(fid, {})[nid] = float(r["quantity"])
        # Fill in zeros for foods missing a nutrient row
        for fid, mapping in list(result.items()):
            for nid in NUTRIENT_ID_LIST:
                mapping.setdefault(nid, 0.0)
        return result

    # ------------------------------------------------------------- users
    def get_user(self, user_id: int) -> User:
        r = self._conn.execute(
            "SELECT id, name, age, gender FROM user WHERE id = ?",
            (user_id,),
        ).fetchone()
        if r is None:
            raise ValueError(f"user {user_id} not found")
        return User(
            id=int(r["id"]),
            name=str(r["name"]),
            age=int(r["age"]),
            gender=str(r["gender"]),
        )

    # ----------------------------------------------- daily reference intake
    def get_dri_for_user(self, user: User) -> Dict[int, Tuple[float, float]]:
        """Return {nutrient_id: (RLL, RUL)} for the 5 mandatory nutrients
        looked up against `dri` by (nutrient_id, low_age <= age <= up_age,
        gender). The `dri` table normalises gender to lowercase, so we
        lowercase the user's gender too. Pregnant/lactation rows are
        ignored for our two female users."""
        gender = (user.gender or "").lower()
        # Map "female"/"male" stored as "Female"/"Male" in user table to the
        # lowercased values used in dri.gender. Ignore special states.
        if gender not in ("male", "female"):
            raise ValueError(f"unsupported gender '{user.gender}' for DRI lookup")

        out: Dict[int, Tuple[float, float]] = {}
        placeholders = ",".join("?" * len(NUTRIENT_ID_LIST))
        rows = self._conn.execute(
            f"""SELECT nutrient_id, RLL, RUL
                FROM dri
                WHERE nutrient_id IN ({placeholders})
                  AND low_age <= ? AND up_age >= ?
                  AND gender = ?""",
            (*NUTRIENT_ID_LIST, user.age, user.age, gender),
        ).fetchall()
        for r in rows:
            nid = int(r["nutrient_id"])
            out[nid] = (float(r["RLL"]), float(r["RUL"]))

        missing = set(NUTRIENT_ID_LIST) - set(out.keys())
        if missing:
            raise RuntimeError(
                f"DRI rows missing for nutrient ids {missing} "
                f"(user age={user.age}, gender={gender})"
            )
        return out

    # ------------------------------------------------- user preferences
    def get_user_preferences(self, user_id: int) -> Dict[int, float]:
        """Return {food_id: preference} from user_foods. Skips NULL
        preference values (those should fall back to foods.preference*)."""
        rows = self._conn.execute(
            """SELECT foodId, preference FROM user_foods
               WHERE userId = ? AND foodId IS NOT NULL""",
            (user_id,),
        ).fetchall()
        out: Dict[int, float] = {}
        for r in rows:
            if r["preference"] is None:
                continue
            out[int(r["foodId"])] = float(r["preference"])
        return out

    # ------------------------------------------------- food groups (lookup)
    def get_food_groups(self) -> Dict[int, str]:
        rows = self._conn.execute(
            "SELECT id, name FROM food_group ORDER BY id"
        ).fetchall()
        return {int(r["id"]): str(r["name"]) for r in rows}


# --------------------------------------------------------------------------
# Smoke test (replaces a tests/ folder per requested layout)
# --------------------------------------------------------------------------

def _smoke_test() -> None:
    db = Database()
    foods = db.get_foods()
    print(f"foods: {len(foods)} (expect 405)")
    assert len(foods) == 405

    nutrients = db.get_food_nutrients()
    print(f"food_nutrients: {len(nutrients)} foods covered "
          f"(of {len(foods)} total)")

    groups = db.get_food_groups()
    print(f"food_group: {len(groups)} (expect 29)")
    assert len(groups) == 29

    for uid in (1, 2):
        u = db.get_user(uid)
        dri = db.get_dri_for_user(u)
        prefs = db.get_user_preferences(uid)
        neg_count = sum(1 for v in prefs.values() if v == -1)
        print(f"user {uid} ({u.name}, age {u.age}, {u.gender}): "
              f"{len(prefs)} prefs ({neg_count} marked -1); "
              f"DRI rows: {len(dri)}")
        for nid, (rll, rul) in dri.items():
            print(f"  nutrient {nid}: RLL={rll}, RUL={rul}")
    db.close()


if __name__ == "__main__":
    # On Windows the default stdout encoding is cp1252; reconfigure to UTF-8
    # so Turkish food names print without crashing.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    _smoke_test()
