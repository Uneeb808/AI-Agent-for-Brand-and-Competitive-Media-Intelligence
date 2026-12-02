"""
database.py

Write path adapted from Tiago Valverde's SQLiteLoadService:
https://www.tiagovalverde.com/posts/building-a-basic-etl-pipeline-in-python-with-oop

Read path (read_mentions / daily_counts) is new code.

Phase 2 additions:
  - mentions.source_type column (default 'news'; 'company' for official feeds)
  - entity_profiles table: canonical display_name, kg_domain, feed_url
  - resolve_entity_casing() now uses entity_profiles instead of a full-table
    scan of mentions on every refresh (removes Claude-flagged bug #2's cost)
"""
from abc import ABC, abstractmethod
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine, text

DB_PATH = "brandpulse.db"
TABLE_NAME = "mentions"
PROFILES_TABLE = "entity_profiles"

_engine = create_engine(f"sqlite:///{DB_PATH}")


def get_engine():
    return _engine


def normalize_entity_key(entity: str) -> str:
    """
    Case- and (simple) plural-insensitive key for matching logical entities.
    'Dubai Airports', 'dubai airports', 'Dubai Airport' all map to
    'dubai airport'. Used for dedup and canonical-casing lookup. NOT a full
    stemmer -- deliberately only collapses a trailing 's' when the word
    doesn't already end in 'ss' (avoids mangling 'Address', 'Business',
    'Class', etc.). Also strips surrounding whitespace.
    """
    e = (entity or "").strip().lower()
    if e.endswith("s") and not e.endswith("ss"):
        e = e[:-1]
    return e


def _ensure_schema(engine):
    """
    Idempotent migrations on the mentions table:
      - is_relevant INTEGER (Phase 1)
      - source_type TEXT DEFAULT 'news' (Phase 2)
    Each ALTER is in its own try/except so one already-applied migration
    doesn't hide the other's failure. On a fresh install, these both fail
    silently (table doesn't exist yet) and the first DataFrame insert
    creates the table with the columns already present (see
    BasicTransformService.transform for news, refresh_company_sources
    for company rows).
    """
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("ALTER TABLE mentions ADD COLUMN is_relevant INTEGER")
    except Exception:
        pass
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("ALTER TABLE mentions ADD COLUMN source_type TEXT DEFAULT 'news'")
    except Exception:
        pass


def _ensure_profiles_schema(engine):
    """entity_profiles: one row per tracked entity. Keyed on
    normalize_entity_key so 'Dubai Airport'/'dubai airports' collapse."""
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(f"""
                CREATE TABLE IF NOT EXISTS {PROFILES_TABLE} (
                    entity_key TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    kg_domain TEXT,
                    feed_url TEXT,
                    feed_discovered_at TEXT,
                    feed_last_checked_at TEXT,
                    created_at TEXT NOT NULL
                )
            """)
    except Exception as e:
        print(f"[database] _ensure_profiles_schema failed: {e}")


_ensure_schema(_engine)
_ensure_profiles_schema(_engine)


class LoadService(ABC):
    @abstractmethod
    def load(self, data):
        pass


class SQLiteLoadService(LoadService):
    def __init__(self, db_path: str = DB_PATH, table_name: str = TABLE_NAME):
        self.engine = create_engine(f"sqlite:///{db_path}") if db_path != DB_PATH else _engine
        self.table_name = table_name

    def load(self, data: pd.DataFrame) -> int:
        if data is None or data.empty:
            return 0
        data = data.copy()

        existing = self._existing_urls(data["entity"].unique().tolist())
        if not existing.empty:
            data["_entity_key"] = data["entity"].map(normalize_entity_key)
            existing = existing.copy()
            existing["_entity_key"] = existing["entity"].map(normalize_entity_key)
            data = data.merge(
                existing[["_entity_key", "url"]],
                on=["_entity_key", "url"],
                how="left",
                indicator=True,
            )
            data = data[data["_merge"] == "left_only"].drop(
                columns=["_merge", "_entity_key"]
            )

        if data.empty:
            return 0

        data["loaded_at"] = datetime.now().isoformat()
        data.to_sql(self.table_name, con=self.engine, if_exists="append", index=False)
        return len(data)

    def _existing_urls(self, entities: list) -> pd.DataFrame:
        """Full-table read filtered in pandas. Cheap at this scale; the
        proper indexed-entity_key fix is deferred to the Postgres migration
        (Claude-flagged bug #2)."""
        if not entities:
            return pd.DataFrame(columns=["entity", "url"])
        target_keys = {normalize_entity_key(e) for e in entities}
        try:
            all_rows = pd.read_sql_query(
                f"SELECT DISTINCT entity, url FROM {self.table_name}",
                self.engine,
            )
        except Exception:
            return pd.DataFrame(columns=["entity", "url"])
        if all_rows.empty:
            return all_rows
        mask = all_rows["entity"].map(normalize_entity_key).isin(target_keys)
        return all_rows[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entity profiles -- canonical display name + feed_url
# ---------------------------------------------------------------------------
def ensure_entity_profile(entity: str, kg_domain: str = None) -> str:
    """
    Return the canonical display_name for this entity, creating the
    entity_profiles row if it doesn't exist yet. Case/plural-insensitive
    via normalize_entity_key. First-seen casing wins as display_name.
    """
    entity = (entity or "").strip()
    if not entity:
        return entity
    key = normalize_entity_key(entity)
    with get_engine().begin() as conn:
        row = conn.execute(
            text(f"SELECT display_name FROM {PROFILES_TABLE} WHERE entity_key = :k"),
            {"k": key},
        ).fetchone()
        if row:
            return row[0]
        conn.execute(
            text(
                f"INSERT INTO {PROFILES_TABLE} "
                f"(entity_key, display_name, kg_domain, created_at) "
                f"VALUES (:k, :d, :g, :t)"
            ),
            {
                "k": key,
                "d": entity,
                "g": kg_domain,
                "t": datetime.now().isoformat(),
            },
        )
    return entity


def resolve_entity_casing(entity: str) -> str:
    """
    Backward-compatible alias for ensure_entity_profile. Kept so existing
    callers (etl.refresh) don't need to change. Now does a keyed lookup on
    entity_profiles instead of a full-table scan of mentions.
    """
    return ensure_entity_profile(entity)


def set_feed_url(entity: str, feed_url: str) -> str:
    """
    Manual override / one-time configuration for an entity's official
    RSS/Atom feed. Creates the profile row if missing. Returns the
    canonical display_name. Safe to call repeatedly.
    """
    display = ensure_entity_profile(entity)
    key = normalize_entity_key(display)
    with get_engine().begin() as conn:
        conn.execute(
            text(
                f"UPDATE {PROFILES_TABLE} "
                f"SET feed_url = :u, feed_discovered_at = :t "
                f"WHERE entity_key = :k"
            ),
            {"u": feed_url, "t": datetime.now().isoformat(), "k": key},
        )
    return display


def get_feed_url(entity: str) -> str:
    """Return the stored feed_url for an entity, or None."""
    key = normalize_entity_key(entity)
    try:
        with get_engine().begin() as conn:
            row = conn.execute(
                text(f"SELECT feed_url FROM {PROFILES_TABLE} WHERE entity_key = :k"),
                {"k": key},
            ).fetchone()
        return row[0] if row else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
def read_mentions(entity: str = None, days: int = 14, include_secondary: bool = False,
                  source_type: str = "news") -> pd.DataFrame:
    """
    Read stored, relevance-verified mention rows, optionally filtered to one
    entity, from the last `days` days.

    source_type:
      'news'    (default) -- only NewsAPI rows; the historical baseline
      'company' -- only official company feeds
      None      -- all source types (use sparingly; the confirmation-tier
                   layer is where sources should be compared, not mixed)

    By default only PRIMARY rows are returned (is_relevant=1). SECONDARY
    rows exist but are excluded from the main baseline unless
    include_secondary=True.
    """
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    relevance_clause = "is_relevant IN (1, 2)" if include_secondary else "is_relevant = 1"
    query = f"SELECT * FROM {TABLE_NAME} WHERE date(publishedAt) >= :cutoff AND {relevance_clause}"
    params = {"cutoff": cutoff}

    if source_type:
        query += " AND source_type = :st"
        params["st"] = source_type

    try:
        df = pd.read_sql_query(query, get_engine(), params=params)
        if entity and not df.empty:
            target_key = normalize_entity_key(entity)
            df = df[df["entity"].map(normalize_entity_key) == target_key].copy()
            df["entity"] = entity  # normalize to caller's casing
        return df
    except Exception:
        return pd.DataFrame()


def daily_counts(entity: str = None, days: int = 14, include_secondary: bool = False,
                 source_type: str = "news") -> pd.DataFrame:
    """Per-entity, per-day mention counts. PRIMARY-only by default. See
    read_mentions for source_type semantics."""
    df = read_mentions(entity=entity, days=days, include_secondary=include_secondary,
                       source_type=source_type)
    if df.empty:
        return pd.DataFrame(columns=["entity", "date", "mentions"])

    df["date"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True).dt.date
    df = df.dropna(subset=["date"])

    return (
        df.groupby(["entity", "date"])
        .size()
        .reset_index(name="mentions")
        .sort_values(["entity", "date"])
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    fake = pd.DataFrame([
        {"title": "Test article", "source": "Test Source", "url": "http://example.com/1",
         "publishedAt": datetime.now().isoformat(), "description": "test", "entity": "TestCo"},
    ])
    n = SQLiteLoadService().load(fake)
    print(f"Loaded {n} row(s)")
    print(read_mentions(entity="TestCo"))
    print(daily_counts(entity="TestCo"))