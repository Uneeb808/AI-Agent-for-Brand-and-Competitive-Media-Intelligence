"""
backfill_relevance.py

Safe to re-run at any time. Evaluates every row with is_relevant IS NULL --
which includes BOTH pre-existing rows stored before the relevance filter
existed, AND rows deferred during a normal refresh because Groq's rate-limit
safety cap was hit or a Groq call failed -- using the exact same
filter_relevant() logic new articles go through.

Nothing is ever deleted:
  - PRIMARY    -> is_relevant set to 1 (counts toward the baseline)
  - SECONDARY  -> is_relevant set to 2 (stored, excluded from the baseline)
  - UNRELATED  -> is_relevant set to 0 (row stays, just excluded from reads)
  - Still ambiguous -> left as NULL, unchanged, safe to try again later

This script does NOT itself call load_dotenv() any more -- relevance.py
now loads .env at module import, so any code path that reaches
filter_relevant() gets GROQ_API_KEY for free. The explicit load_dotenv()
call below is kept as belt-and-suspenders: if relevance.py is ever
refactored to drop its module-level load, this script still works.

An earlier version of this script hardcoded every confirmed row to
`is_relevant = 1` regardless of what filter_relevant() actually returned --
which would have silently mislabeled every backfilled SECONDARY row as
PRIMARY, contaminating exactly the baseline this whole system exists to
protect. Fixed by grouping confirmed rows by their ACTUAL returned value
(1 or 2) rather than assuming one value for anything "confirmed".

Run with:  python backfill_relevance.py
"""
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import bindparam, text
from database import get_engine, TABLE_NAME, normalize_entity_key

from database import get_engine, TABLE_NAME
from relevance import filter_relevant

# relevance.py already calls load_dotenv() at import, but keep this here so
# the script is self-contained if that ever changes.
load_dotenv()


def backfill():
    engine = get_engine()

    try:
        pending = pd.read_sql_query(
            f"SELECT rowid AS _rowid, * FROM {TABLE_NAME} WHERE is_relevant IS NULL", engine
        )
    except Exception as e:
        print(f"Nothing to backfill (table may not exist yet): {e}")
        return

    if pending.empty:
        print("No unevaluated rows found -- nothing to backfill.")
        return

    print(f"Found {len(pending)} unevaluated row(s) across {pending['entity'].nunique()} entit(y/ies).\n")

    total_primary, total_secondary, total_rejected, total_still_deferred = 0, 0, 0, 0

    for _, group in pending.groupby(pending["entity"].map(normalize_entity_key)):
        entity = group["entity"].value_counts().idxmax()
        surviving = filter_relevant(entity, group)

        surviving_rowids = set(surviving["_rowid"]) if not surviving.empty else set()
        rejected_rowids = [int(r) for r in group["_rowid"] if r not in surviving_rowids]

        primary_rowids, secondary_rowids, still_deferred_rowids = [], [], []
        if not surviving.empty:
            for _, r in surviving.iterrows():
                rowid = int(r["_rowid"])
                if pd.isna(r["is_relevant"]):
                    still_deferred_rowids.append(rowid)
                elif r["is_relevant"] == 1:
                    primary_rowids.append(rowid)
                elif r["is_relevant"] == 2:
                    secondary_rowids.append(rowid)
                else:
                    still_deferred_rowids.append(rowid)  # unexpected value -- don't guess, leave for review

        with engine.begin() as conn:
            for value, ids in ((1, primary_rowids), (2, secondary_rowids), (0, rejected_rowids)):
                if ids:
                    conn.execute(
                        text(f"UPDATE {TABLE_NAME} SET is_relevant = :val WHERE rowid IN :ids")
                        .bindparams(bindparam("ids", expanding=True)),
                        {"val": value, "ids": ids},
                    )

        print(f"  {entity}: {len(primary_rowids)} PRIMARY, {len(secondary_rowids)} SECONDARY, "
              f"{len(rejected_rowids)} UNRELATED, {len(still_deferred_rowids)} still deferred (retry later)")

        total_primary += len(primary_rowids)
        total_secondary += len(secondary_rowids)
        total_rejected += len(rejected_rowids)
        total_still_deferred += len(still_deferred_rowids)

    print(f"\nDone. {total_primary} PRIMARY, {total_secondary} SECONDARY, "
          f"{total_rejected} UNRELATED, {total_still_deferred} still unresolved.")
    print("Nothing was deleted. Re-run this script later to retry anything still unresolved.")


if __name__ == "__main__":
    backfill()