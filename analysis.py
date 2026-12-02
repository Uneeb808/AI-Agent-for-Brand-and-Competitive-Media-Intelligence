"""
analysis.py

Anomaly detection: robust modified Z-score (median + MAD) with zero-fill
and baseline exclusion. See detect_anomalies() docstring for the reasoning.

generate_report() builds on top of detect_anomalies() + daily_counts().
"""
from datetime import date, timedelta

import pandas as pd

from database import daily_counts


def detect_anomalies(entities: list, days: int = 30, threshold: float = 3.5) -> list:
    """
    Robust Z-score (median + MAD) anomaly detection with zero-fill and
    baseline exclusion.

    Why each choice:
      - Zero-fill: daily_counts() only returns days that have articles.
        A day with 0 mentions is not the same as a day that doesn't
        exist. We reindex to a complete date range before computing
        stats, so a spike against a mostly-quiet baseline is visible.
      - Median + MAD (Median Absolute Deviation): mean and std are
        skewed by outliers. If today IS the anomaly, including it in
        the baseline inflates the mean and shrinks the z-score. Median
        and MAD are robust to single large observations.
      - Exclude the observation being tested: we compare today against
        a baseline that does NOT include today. Asking "is today unusual
        against a mean that includes today?" is circular.
      - Minimum history: with fewer than 14 days of baseline, no
        meaningful statistical claim is possible. Return nothing.
      - Threshold 3.5: standard modified-Z cutoff for MAD-based
        detection (Iglewicz & Hoaglin). Higher than the naive 2.0
        mean/std threshold because MAD is a tighter estimator; a 3.5
        modified-Z is roughly equivalent to a 2.0-2.5 conventional Z.
    """
    anomalies = []
    MIN_BASELINE_DAYS = 14

    for entity in entities:
        df = daily_counts(entity=entity, days=days)
        if df.empty:
            continue

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        df = df.dropna(subset=["date"]).sort_values("date")
        if df.empty:
            continue

        # Zero-fill: build the full date range and left-join counts.
        latest_date = df["date"].max()
        full_range = [
            (latest_date - timedelta(days=i)) for i in range(days - 1, -1, -1)
        ]
        counts_by_date = dict(zip(df["date"], df["mentions"].astype(int)))
        series = pd.Series(
            [counts_by_date.get(d, 0) for d in full_range],
            index=full_range,
        )

        if len(series) < MIN_BASELINE_DAYS + 1:
            continue

        # Exclude the latest observation from the baseline.
        baseline = series.iloc[:-1]
        latest_value = int(series.iloc[-1])

        median = float(baseline.median())
        mad = float((baseline - median).abs().median())

        if mad == 0:
            # Degenerate baseline (all zeros or all identical). Only
            # flag if the latest value is a genuine departure, with a
            # small fixed floor so we don't divide by zero.
            if latest_value > median and latest_value >= 3:
                anomalies.append({
                    "entity": entity,
                    "date": str(series.index[-1]),
                    "mentions": latest_value,
                    "baseline_median": round(median, 1),
                    "baseline_mad": 0.0,
                    "modified_z": None,
                    "direction": "spike",
                    "note": "baseline flat; flagged by absolute departure",
                })
            continue

        modified_z = 0.6745 * (latest_value - median) / mad

        if abs(modified_z) > threshold:
            anomalies.append({
                "entity": entity,
                "date": str(series.index[-1]),
                "mentions": latest_value,
                "baseline_median": round(median, 1),
                "baseline_mad": round(mad, 2),
                "modified_z": round(modified_z, 2),
                "direction": "spike" if modified_z > 0 else "drop",
            })

    return anomalies


def generate_report(entities: list, days: int = 30) -> str:
    """Build a short Markdown competitive-intelligence brief."""
    lines = [
        "# AI Agent for Brand and Competitive Media Intelligence -- Report",
        f"_Generated {date.today().isoformat()}_",
        "",
    ]

    anomalies = detect_anomalies(entities, days=days)
    if anomalies:
        lines.append("## Coverage Anomalies")
        for a in anomalies:
            if a["modified_z"] is None:
                z_part = "baseline flat, absolute departure"
            else:
                z_part = f"modified z={a['modified_z']}"
            lines.append(
                f"- **{a['entity']}** -- {a['direction']} on {a['date']}: "
                f"{a['mentions']} mentions vs. median "
                f"{a['baseline_median']} (MAD {a['baseline_mad']}, {z_part})"
            )
        lines.append("")
    else:
        lines.append("## Coverage Anomalies")
        lines.append("None detected in the last check.")
        lines.append("")

    lines.append("## Recent Mention Volume")
    for entity in entities:
        df = daily_counts(entity=entity, days=days)
        total = int(df["mentions"].sum()) if not df.empty else 0
        lines.append(f"- **{entity}**: {total} mentions in the last {days} days")

    return "\n".join(lines)


if __name__ == "__main__":
    # Quick manual smoke test: python analysis.py
    entities = ["TestCo"]
    print(detect_anomalies(entities))
    print()
    print(generate_report(entities))