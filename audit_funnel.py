"""
audit_funnel.py

Read-only diagnostic. Does not modify the database, does not change any
pipeline behavior. Run this to get real numbers for the acquisition-vs-
relevance question, instead of guessing.

Two things it reports, per entity:

1. LIVE FUNNEL (one fresh NewsAPI call, same request news_client.py makes):
   totalResults reported by NewsAPI, raw articles actually returned,
   articles surviving URL dedup (within this single batch), articles
   confidently rejected by relevance.py, articles deferred (ambiguous,
   not yet confirmed), articles confirmed relevant.

2. CURRENT DB STATE (no network call): how many stored rows for this
   entity are is_relevant=1 / 0 / NULL right now -- this is the only way
   to see how much history is sitting invisible behind an unresolved
   NULL, which read_mentions() excludes by default.

Run with:  python audit_funnel.py "Apple" "Tesla" "Dubai Airport"
"""
import os
import sys

import pandas as pd
from dotenv import load_dotenv

from database import get_engine, TABLE_NAME
from news_client import NewsAPIExtractService
from relevance import filter_relevant

load_dotenv()


def live_funnel(entity: str, api_key: str) -> dict:
    extractor = NewsAPIExtractService(entity=entity, api_key=api_key)
    raw_df = extractor.extract()  # single call; totalResults/pages read from its own stats below,
                                    # not a second duplicate request
    stats = extractor.last_fetch_stats

    after_dedup = raw_df.drop_duplicates(subset="url")

    filtered = filter_relevant(entity, after_dedup) if not after_dedup.empty else after_dedup
    n_primary = int((filtered["is_relevant"] == 1).sum()) if not filtered.empty else 0
    n_secondary = int((filtered["is_relevant"] == 2).sum()) if not filtered.empty else 0
    n_deferred = int(filtered["is_relevant"].isna().sum()) if not filtered.empty else 0
    n_rejected = len(after_dedup) - len(filtered)

    return {
        "totalResults (NewsAPI's own count)": stats.get("totalResults"),
        "pages fetched": stats.get("pages_fetched"),
        "pageSize": extractor.page_size,
        "raw articles received": stats.get("raw_articles_fetched"),
        "after URL dedup (this batch)": len(after_dedup),
        "rejected as UNRELATED (is_relevant=0)": n_rejected,
        "deferred (ambiguous, unresolved)": n_deferred,
        "confirmed PRIMARY (is_relevant=1)": n_primary,
        "confirmed SECONDARY (is_relevant=2)": n_secondary,
    }


def db_state(entity: str) -> dict:
    engine = get_engine()
    try:
        df = pd.read_sql_query(
            f"SELECT is_relevant, COUNT(*) as n FROM {TABLE_NAME} WHERE entity = :e GROUP BY is_relevant",
            engine, params={"e": entity},
        )
    except Exception:
        return {"PRIMARY (1)": 0, "SECONDARY (2)": 0, "UNRELATED (0)": 0, "unresolved (NULL)": 0, "note": "table not found"}

    counts = {"PRIMARY (1)": 0, "SECONDARY (2)": 0, "UNRELATED (0)": 0, "unresolved (NULL)": 0}
    for _, row in df.iterrows():
        if pd.isna(row["is_relevant"]):
            key = "unresolved (NULL)"
        elif row["is_relevant"] == 1:
            key = "PRIMARY (1)"
        elif row["is_relevant"] == 2:
            key = "SECONDARY (2)"
        else:
            key = "UNRELATED (0)"
        counts[key] = int(row["n"])
    return counts


if __name__ == "__main__":
    entities = sys.argv[1:] or ["Apple", "Tesla", "Dubai Airport"]
    api_key = os.getenv("NEWSAPI_KEY")

    for entity in entities:
        print(f"\n{'='*60}\n{entity}\n{'='*60}")

        print("\n-- Current DB state (no network call) --")
        for k, v in db_state(entity).items():
            print(f"  {k}: {v}")

        if not api_key:
            print("\n(NEWSAPI_KEY not set -- skipping live funnel. Set it in .env to see totalResults.)")
            continue

        print("\n-- Live funnel (one fresh NewsAPI call) --")
        try:
            for k, v in live_funnel(entity, api_key).items():
                print(f"  {k}: {v}")
        except Exception as e:
            print(f"  Live fetch failed: {e}")