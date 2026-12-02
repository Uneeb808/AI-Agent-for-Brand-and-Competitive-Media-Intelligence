"""
events.py

New intelligence layer, operating entirely on data already in the existing
SQLite database via database.py's read_mentions() / daily_counts(). No new
data source, no new database, no ML models or embeddings.

Moved here (not duplicated): DEVELOPMENT_KEYWORDS / CATEGORY_ORDER /
detect_category() used to live only inside dashboard.py. They now live here
as the single source of truth; dashboard.py imports them instead of
redefining them, so the existing Competitive Developments table and the new
clustering below always agree on what counts as which category.

Four things live here:
  1. detect_category()      -- clause-scoped category detection
  2. get_event_clusters()   -- deterministic event clustering with
                                transitive closure
  3. change_detection()     -- period-over-period comparison with an
                                absolute-count gate on percentages
  4. score_priority()       -- transparent, explainable "Signal Priority"

get_event_intelligence() is the single orchestrating function tools.py and
dashboard.py both call.
"""
import re
from datetime import date, timedelta

import pandas as pd

from database import read_mentions, daily_counts

# ---------------------------------------------------------------------------
# 1. Category detection (relocated verbatim from dashboard.py)
# ---------------------------------------------------------------------------
DEVELOPMENT_KEYWORDS = {
    "Acquisition": ["acquisition", "acquires", "acquired", "acquiring", "merger", "merges", "buys", "bought"],
    "Partnership": ["partnership", "partners with", "partnered with", "collaboration", "collaborates", "alliance", "joint venture"],
    "New Service": ["new service", "service launch", "introduces service", "launches service"],
    "Expansion": ["expansion", "expands", "expanding", "opens new", "enters market", "new market"],
    "Marketing / Publicity": ["marketing campaign", "ad campaign", "publicity", "rebrand", "rebranding", "sponsorship"],
    "Product Launch / Update": ["launch", "launched", "launches", "launching", "new feature", "feature update",
                                 "unveil", "unveils", "unveiled", "rolls out", "roll out", "update", "updated"],
}
CATEGORY_ORDER = ["Acquisition", "Partnership", "New Service", "Expansion", "Marketing / Publicity", "Product Launch / Update"]

# Rough, explicitly-labeled strategic weight per category, used only as one
# small input to Signal Priority below -- NOT a claim of actual business or
# financial importance. Acquisitions/partnerships are rarer and typically
# more structurally significant than a routine feature update, which is the
# only judgment this encodes.
CATEGORY_WEIGHT = {
    "Acquisition": 15,
    "Partnership": 12,
    "Expansion": 10,
    "New Service": 8,
    "Marketing / Publicity": 6,
    "Product Launch / Update": 6,
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "in", "on", "of", "for", "with",
    "its", "is", "are", "at", "by", "as", "after", "from", "this", "that",
    "new", "will", "has", "have", "over", "into", "out", "up",
}


def _tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


_CLAUSE_SPLIT = re.compile(r"[:;]|,\s+(?:but|while|whereas|however|although)\b|\s+(?:but|while|whereas|however)\s+")


def _clauses(text: str) -> list:
    return [c.strip() for c in _CLAUSE_SPLIT.split(text.lower()) if c.strip()]


def detect_category(title, description, entity=None):
    """
    Confirmed bug: "T-Mobile questions Starlink Mobile launch: can't even get
    through a Tesla windshield" was classified as a Tesla "Product Launch"
    purely because "Tesla" and "launch" both appear SOMEWHERE in the text --
    with zero regard for whose launch it is. Fix, general and not hardcoded
    to this headline: when `entity` is given, only match a category keyword
    if it appears in the SAME CLAUSE as the entity's name, not merely the
    same article. Clauses are split on colons/semicolons and contrast
    conjunctions (but/while/however/although) -- cheap, deterministic,
    catches exactly this "X does A: Y about entity" sentence shape. Falls
    back to whole-text matching when no entity is given (legacy callers).
    """
    text = f"{title or ''} {description or ''}"

    if entity is None:
        text_l = text.lower()
        for category in CATEGORY_ORDER:
            if any(kw in text_l for kw in DEVELOPMENT_KEYWORDS[category]):
                return category
        return None

    entity_words = [w for w in _tokenize(entity) if w] or [entity.lower()]
    for clause in _clauses(text):
        if not all(re.search(rf"\b{re.escape(w)}\b", clause) for w in entity_words):
            continue  # entity not (fully) named in this clause -- skip it
        for category in CATEGORY_ORDER:
            if any(kw in clause for kw in DEVELOPMENT_KEYWORDS[category]):
                return category
    return None


def _article_words(title: str, description: str, entity: str) -> set:
    """
    Title-only token set for similarity. Description is deliberately
    excluded: it's a body-text snippet, and including it dilutes the
    title-to-title signal that actually indicates "same event". Confirmed
    bug: the three Roadster articles and the three iPhone Duo articles
    were kept separate purely because their descriptions were distinct.
    """
    words = set(re.findall(r"[a-z0-9']+", (title or "").lower()))
    words -= _STOPWORDS
    words -= set(re.findall(r"[a-z0-9']+", (entity or "").lower()))
    return words


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# 2. Event clustering
# ---------------------------------------------------------------------------
def get_event_clusters(entities: list, days: int = 30, gap_days: int = 4,
                        title_similarity_threshold: float = 0.08) -> list:
    """
    Group already-categorized articles into events, deterministically:
    two articles join the same event only if they share the same entity AND
    the same detected category AND are published within `gap_days` of the
    event's most recent article AND their titles share at least
    `title_similarity_threshold` word overlap (Jaccard, entity name and
    stopwords excluded).

    Merge rule (v4): merge if within time window AND either (a) titles
    share >=2 significant content words (survives long headlines where
    Jaccard dilution makes the ratio meaningless), or (b) Jaccard clears
    the (lowered) threshold. After any merge, transitively collapse any
    other open cluster whose vocabulary now overlaps by >=2 words.

    This is intentionally conservative: if similarity is borderline,
    articles stay in SEPARATE events rather than being merged on a guess.
    """
    events = []

    for entity in entities:
        df = read_mentions(entity=entity, days=days)
        if df.empty:
            continue

        df = df.copy()
        df["category"] = df.apply(lambda r: detect_category(r.get("title"), r.get("description"), entity=entity), axis=1)
        df = df.dropna(subset=["category"])
        if df.empty:
            continue

        df["pub_date"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True).dt.date
        df = df.dropna(subset=["pub_date"]).sort_values("pub_date")

        for category, cat_df in df.groupby("category"):
            open_clusters = []  # list of dicts: {articles: [...], last_date, rep_words}

            for _, row in cat_df.iterrows():
                row_words = _article_words(row["title"], row.get("description"), entity)
                placed = False

                for cluster in open_clusters:
                    gap = (row["pub_date"] - cluster["last_date"]).days
                    shared = len(row_words & cluster["rep_words"])
                    if gap <= gap_days and (
                        shared >= 2
                        or _jaccard(row_words, cluster["rep_words"]) >= title_similarity_threshold
                    ):
                        cluster["articles"].append(row)
                        cluster["last_date"] = max(cluster["last_date"], row["pub_date"])
                        cluster["rep_words"] |= row_words
                        placed = True
                        # Transitive closure: after absorbing this article,
                        # the widened cluster may now overlap with another
                        # open cluster that it didn't overlap with before.
                        # Loop until no further merges are possible.
                        # Motivating case: Roadster headlines A1, A2, A3
                        # where A2~A3 share 1 word, A1~A2 share 2, A1~A3
                        # share 2. A3 must join via A1's contribution to
                        # the cluster vocabulary.
                        changed = True
                        while changed:
                            changed = False
                            for i, other in enumerate(open_clusters):
                                if other is cluster:
                                    continue
                                if len(cluster["rep_words"] & other["rep_words"]) >= 2:
                                    cluster["articles"].extend(other["articles"])
                                    cluster["last_date"] = max(cluster["last_date"], other["last_date"])
                                    cluster["rep_words"] |= other["rep_words"]
                                    # Remove by index, not by value. list.remove
                                    # compares via == which recurses into the
                                    # dict's values, including the "articles"
                                    # list of pandas Series -> returns a Series
                                    # -> raises ValueError. Index pop sidesteps
                                    # equality entirely.
                                    open_clusters.pop(i)
                                    changed = True
                                    break
                        break

                if not placed:
                    open_clusters.append({
                        "articles": [row],
                        "last_date": row["pub_date"],
                        "rep_words": row_words,
                    })

            for cluster in open_clusters:
                arts = cluster["articles"]
                dates = [a["pub_date"] for a in arts]
                sources = sorted({a["source"] for a in arts if a.get("source")})
                events.append({
                    "entity": entity,
                    "category": category,
                    "representative_title": arts[0]["title"],
                    "start_date": min(dates),
                    "end_date": max(dates),
                    "article_count": len(arts),
                    "source_count": len(sources),
                    "sources": sources,
                    "articles": [
                        {
                            "title": a["title"],
                            "source": a.get("source"),
                            "url": a.get("url"),
                            "published_at": str(a["pub_date"]),
                        }
                        for a in arts
                    ],
                })

    events.sort(key=lambda e: e["end_date"], reverse=True)
    return events


# ---------------------------------------------------------------------------
# 3. Period-over-period change detection
# ---------------------------------------------------------------------------
def change_detection(entity: str, period_days: int = 7) -> dict:
    """
    Compares the last `period_days` against the equivalent PRIOR period --
    a different question from analysis.py's z-score, which asks "is today
    unusual against its own recent variation?". This asks "how did the last
    week compare with the week before it?".

    Percentage change is gated on an absolute-count floor: if both periods
    have fewer than 5 mentions, the percentage is withheld and raw counts
    are reported instead. "300% increase" from 1 to 4 articles is
    technically true but misleading.
    """
    df = daily_counts(entity=entity, days=period_days * 2)

    today = date.today()
    current_start = today - timedelta(days=period_days - 1)
    previous_start = today - timedelta(days=2 * period_days - 1)
    previous_end = today - timedelta(days=period_days)

    if df.empty:
        current_total, previous_total = 0, 0
        current_categories, previous_categories = set(), set()
    else:
        current_mask = df["date"] >= current_start
        previous_mask = (df["date"] >= previous_start) & (df["date"] <= previous_end)
        current_total = int(df.loc[current_mask, "mentions"].sum())
        previous_total = int(df.loc[previous_mask, "mentions"].sum())

        articles = read_mentions(entity=entity, days=period_days * 2)
        current_categories, previous_categories = set(), set()
        if not articles.empty:
            articles = articles.copy()
            articles["pub_date"] = pd.to_datetime(articles["publishedAt"], errors="coerce", utc=True).dt.date
            articles["category"] = articles.apply(lambda r: detect_category(r.get("title"), r.get("description"), entity=entity), axis=1)
            articles = articles.dropna(subset=["pub_date", "category"])
            current_categories = set(articles.loc[articles["pub_date"] >= current_start, "category"])
            previous_categories = set(articles.loc[
                (articles["pub_date"] >= previous_start) & (articles["pub_date"] <= previous_end), "category"
            ])

    if previous_total == 0 and current_total == 0:
        pct_change = None
        change_note = "No coverage in either period."
    elif previous_total == 0:
        pct_change = None
        change_note = f"New coverage: {current_total} mentions with no prior-period baseline (insufficient history for a percentage)."
    elif max(current_total, previous_total) < 5:
        # Absolute gate: percentages on tiny counts ("300% increase"
        # from 1 to 4 articles) are technically true but misleading.
        # Report raw counts and withhold the percentage.
        pct_change = None
        change_note = (
            f"Current: {current_total} mentions; previous: {previous_total}. "
            f"Insufficient volume for a meaningful percentage change."
        )
    else:
        pct_change = round((current_total - previous_total) / previous_total * 100, 1)
        change_note = f"{'Increased' if pct_change >= 0 else 'Decreased'} {abs(pct_change)}% vs. the previous {period_days} days."

    return {
        "entity": entity,
        "period_days": period_days,
        "current_total": current_total,
        "previous_total": previous_total,
        "pct_change": pct_change,
        "change_note": change_note,
        "new_categories": sorted(current_categories - previous_categories),
        "disappeared_categories": sorted(previous_categories - current_categories),
    }


# ---------------------------------------------------------------------------
# 4. Signal Priority -- transparent, explainable, not a financial claim
# ---------------------------------------------------------------------------
def score_priority(event: dict, baseline_avg_daily: float) -> dict:
    """
    "Signal Priority" answers only: how strongly should a human investigate
    this? It is NOT a business-impact, financial-impact, or market-impact
    score -- none of those can be honestly derived from coverage data alone.

    Every point below traces to one factor computed from stored data; the
    weights are simple fixed buckets, not a trained or fitted model.
    """
    reasons = []
    score = 0

    duration_days = max(1, (event["end_date"] - event["start_date"]).days + 1)
    avg_daily_during = event["article_count"] / duration_days

    if baseline_avg_daily <= 0:
        # Withhold judgment -- "no history" is not evidence of a spike.
        # Previously awarded 30/30 (same as a 6x+ real spike), which made
        # a single uncorroborated article in a weighted category score
        # "Medium priority" on cold start. A small flat bonus is enough
        # to nudge genuinely new categories upward without pretending
        # novelty == significance.
        coverage_pts = 5
        reasons.append("New coverage with no prior baseline (insufficient history to judge abnormality)")
    else:
        ratio = avg_daily_during / baseline_avg_daily
        if ratio >= 6:
            coverage_pts = 30
        elif ratio >= 3:
            coverage_pts = 25
        elif ratio >= 1.5:
            coverage_pts = 15
        else:
            coverage_pts = 5
        reasons.append(f"Coverage ~{ratio:.1f}x the entity's recent daily baseline")
    score += coverage_pts

    n = event["article_count"]
    if n >= 10:
        article_pts = 20
    elif n >= 6:
        article_pts = 18
    elif n >= 3:
        article_pts = 12
    else:
        article_pts = 5
    score += article_pts
    reasons.append(f"Supported by {n} article{'s' if n != 1 else ''}")

    s = event["source_count"]
    if s >= 5:
        source_pts = 20
    elif s >= 3:
        source_pts = 14
    elif s >= 2:
        source_pts = 8
    else:
        source_pts = 0
    score += source_pts
    reasons.append(f"Reported by {s} independent source{'s' if s != 1 else ''}")

    if duration_days >= 4:
        persistence_pts = 15
        reasons.append(f"Coverage persisted across {duration_days} days")
    elif duration_days >= 2:
        persistence_pts = 8
        reasons.append(f"Coverage spanned {duration_days} days")
    else:
        persistence_pts = 0
    score += persistence_pts

    category_pts = CATEGORY_WEIGHT.get(event["category"], 6)
    score += category_pts
    reasons.append(f"Category: {event['category']} (weight {category_pts}/15)")

    if score >= 70:
        tier = "High"
    elif score >= 40:
        tier = "Medium"
    else:
        tier = "Low"

    return {"score": score, "tier": tier, "reasons": reasons}


# ---------------------------------------------------------------------------
# Orchestrator -- the one function tools.py and dashboard.py call
# ---------------------------------------------------------------------------
def get_event_intelligence(entities: list, days: int = 30, period_days: int = 7) -> dict:
    """Per entity: clustered events (with Signal Priority) + period-over-period change."""
    events = get_event_clusters(entities, days=days)

    # Baseline for priority scoring: entity's overall average daily mention
    # volume over the lookback window (reuses the existing daily_counts()).
    baselines = {}
    for entity in entities:
        dc = daily_counts(entity=entity, days=days)
        if dc.empty:
            baselines[entity] = 0.0
        else:
            # Zero-fill: divide total mentions by the FULL window length,
            # not by the number of days that happened to have articles.
            # daily_counts() omits zero-mention days, so its .mean() is an
            # average over "active days" only -- confirmed ~5x inflated on
            # sparse entities (Tesla: 7.83/day over 6 active days vs.
            # 1.57/day over 30 calendar days). Every event was being
            # compared against an inflated baseline, collapsing all
            # priority tiers to Low.
            baselines[entity] = float(dc["mentions"].sum()) / max(1, days)

    for event in events:
        priority = score_priority(event, baselines.get(event["entity"], 0.0))
        event["priority_score"] = priority["score"]
        event["priority_tier"] = priority["tier"]
        event["priority_reasons"] = priority["reasons"]
        event["start_date"] = str(event["start_date"])
        event["end_date"] = str(event["end_date"])

    events.sort(key=lambda e: e["priority_score"], reverse=True)

    changes = {entity: change_detection(entity, period_days=period_days) for entity in entities}

    return {"events": events, "changes": changes}


if __name__ == "__main__":
    # Quick manual smoke test: python events.py (run after some data is loaded)
    import json
    result = get_event_intelligence(["TestCo"], days=30)
    print(json.dumps(result, indent=2, default=str))