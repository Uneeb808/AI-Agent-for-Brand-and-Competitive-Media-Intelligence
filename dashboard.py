"""
dashboard.py

Streamlit analytics view for the AI Agent for Brand and Competitive Media
Intelligence project. Reads from the SAME SQLite database
and the SAME database.py functions the AI agent's tools already use --
there is no second database and no duplicate ETL pipeline here. This file
only visualizes what news_client.py -> etl.py -> database.py already stored.

Run with:  streamlit run dashboard.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from database import read_mentions, daily_counts, get_engine
from events import detect_category, get_event_intelligence

st.set_page_config(page_title="Media Intelligence Agent", layout="wide")
st.title("AI Agent for Brand and Competitive Media Intelligence")
st.caption("Reads the same brandpulse.db the AI agent's tools use. Run a refresh from `python main.py` first if this looks empty.")


@st.cache_data(ttl=30)
def get_available_entities():
    """Distinct entities currently stored -- reuses the existing engine, no new table/query logic."""
    try:
        df = pd.read_sql_query("SELECT DISTINCT entity FROM mentions ORDER BY entity", get_engine())
        return df["entity"].tolist()
    except Exception:
        return []


@st.cache_data(ttl=30)
def load_daily_counts(days: int):
    """Thin cached wrapper around the existing database.daily_counts()."""
    return daily_counts(entity=None, days=days)


all_entities = get_available_entities()

if not all_entities:
    st.warning(
        "No data in brandpulse.db yet. Run `python main.py` and ask the agent to "
        "refresh your watchlist (e.g. \"refresh coverage for Tesla and Rivian\"), then reload this page."
    )
    st.stop()

# ---------------- Controls ----------------
col1, col2 = st.columns([3, 1])
with col1:
    selected_entities = st.multiselect(
        "Entities to compare", options=all_entities, default=all_entities
    )
with col2:
    days = st.selectbox("Lookback window", options=[7, 14, 30, 60, 90], index=2)

if not selected_entities:
    st.info("Select at least one entity above.")
    st.stop()

daily_df = load_daily_counts(days)
daily_df = daily_df[daily_df["entity"].isin(selected_entities)]

if daily_df.empty:
    st.info(f"No mentions in the last {days} days for the selected entities. Try a longer lookback window or refresh the database.")
    st.stop()

totals = (
    daily_df.groupby("entity")["mentions"]
    .sum()
    .reset_index()
    .sort_values("mentions", ascending=False)
)
grand_total = int(totals["mentions"].sum())
totals["share_pct"] = (totals["mentions"] / grand_total * 100).round(1)

# ---------------- 1. KPI metrics ----------------
st.subheader("Coverage Totals")
kpi_cols = st.columns(len(totals) + 1)
for col, (_, row) in zip(kpi_cols, totals.iterrows()):
    col.metric(row["entity"], f"{int(row['mentions'])} mentions", f"{row['share_pct']}% share")
kpi_cols[-1].metric("Combined total", f"{grand_total} mentions", f"{len(selected_entities)} entities")

st.divider()

# ---------------- 2. Entity comparison + 4. Coverage share ----------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Entity Comparison")
    fig_bar = px.bar(totals, x="entity", y="mentions", text="mentions")
    fig_bar.update_layout(xaxis_title="", yaxis_title="Total mentions", showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

with chart_col2:
    st.subheader("Coverage Share")
    fig_pie = px.pie(totals, names="entity", values="mentions", hole=0.45)
    fig_pie.update_traces(textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

# ---------------- 3. Daily mention trend ----------------
st.subheader(f"Daily Mention Trend (last {days} days)")
fig_line = px.line(daily_df, x="date", y="mentions", color="entity", markers=True)
fig_line.update_layout(xaxis_title="", yaxis_title="Mentions per day")
st.plotly_chart(fig_line, use_container_width=True)

with st.expander("Show raw daily counts"):
    st.dataframe(daily_df.sort_values(["entity", "date"]), use_container_width=True)

# ---------------- 5. Competitive Developments ----------------
# detect_category() now lives in events.py (single source of truth, shared
# with the new Event Intelligence section below) -- no logic changed here,
# only where it's defined.

@st.cache_data(ttl=30)
def load_all_articles(days: int):
    return read_mentions(entity=None, days=days)


def before_after_counts(entity, dev_date, entity_daily_lookup, window=3):
    before = sum(int(entity_daily_lookup.get((entity, dev_date - pd.Timedelta(days=i)), 0)) for i in range(1, window + 1))
    after = sum(int(entity_daily_lookup.get((entity, dev_date + pd.Timedelta(days=i)), 0)) for i in range(0, window))
    return before, after


st.divider()
st.subheader("Competitive Developments")
st.caption(
    "Detected via simple keyword matching on stored article titles/descriptions. "
    "Shown only where an actual stored article supports it -- not inferred or predicted."
)

articles_df = load_all_articles(days)
articles_df = articles_df[articles_df["entity"].isin(selected_entities)].copy()

if articles_df.empty:
    st.info("No stored articles for the selected entities/window.")
else:
    articles_df["category"] = articles_df.apply(
        lambda r: detect_category(r.get("title"), r.get("description"), entity=r.get("entity")), axis=1
    )
    dev_df = articles_df.dropna(subset=["category"]).copy()

    if dev_df.empty:
        st.info("No keyword-matched developments found for the selected entities/window.")
    else:
        dev_df["date"] = pd.to_datetime(dev_df["publishedAt"], errors="coerce", utc=True).dt.date
        dev_df = dev_df.dropna(subset=["date"]).sort_values("date", ascending=False)

        daily_lookup = {(row["entity"], row["date"]): row["mentions"] for _, row in daily_df.iterrows()}
        before_vals, after_vals = [], []
        for _, row in dev_df.iterrows():
            b, a = before_after_counts(row["entity"], row["date"], daily_lookup, window=3)
            before_vals.append(b)
            after_vals.append(a)
        dev_df["mentions_before_3d"] = before_vals
        dev_df["mentions_after_3d"] = after_vals

        display_df = dev_df[[
            "entity", "category", "date", "title", "source", "url",
            "mentions_before_3d", "mentions_after_3d",
        ]].rename(columns={
            "entity": "Entity", "category": "Category", "date": "Published",
            "title": "Article Title", "source": "Source", "url": "URL",
            "mentions_before_3d": "Mentions Before (3d)", "mentions_after_3d": "Mentions After (3d)",
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={"URL": st.column_config.LinkColumn("URL")},
        )
        st.caption("Before/After = total daily mention volume for that entity in the 3 days before vs. the 3 days from the article's publication date. Volume only -- not a claim of causation.")

        dev_counts = dev_df.groupby("entity").size().reset_index(name="developments").sort_values("developments", ascending=False)
        fig_dev = px.bar(dev_counts, x="entity", y="developments", text="developments")
        fig_dev.update_layout(xaxis_title="", yaxis_title="Development-related mentions", showlegend=False)
        st.plotly_chart(fig_dev, use_container_width=True)

# ---------------- 6. Event Intelligence (NEW) ----------------
st.divider()
st.subheader("Event Intelligence")
st.caption(
    "Groups the same underlying development's articles into one event, compares this "
    "period against the previous one, and ranks events by Signal Priority -- how strongly "
    "each deserves investigation, based only on coverage volume, source count, and "
    "persistence. This is not a financial or business-impact score."
)


@st.cache_data(ttl=30)
def load_event_intelligence(entities: tuple, days: int):
    return get_event_intelligence(list(entities), days=days, period_days=7)


intel = load_event_intelligence(tuple(sorted(selected_entities)), days)

with st.expander("What changed in the last 7 days vs. the previous 7", expanded=True):
    for entity, change in intel["changes"].items():
        cols = st.columns([2, 3])
        cols[0].markdown(f"**{entity}**")
        cols[1].write(change["change_note"])
        tag_bits = []
        if change["new_categories"]:
            tag_bits.append(f"New: {', '.join(change['new_categories'])}")
        if change["disappeared_categories"]:
            tag_bits.append(f"No longer active: {', '.join(change['disappeared_categories'])}")
        if tag_bits:
            cols[1].caption(" | ".join(tag_bits))

events_list = intel["events"]
if not events_list:
    st.info("No categorized developments in this window to cluster into events.")
else:
    tier_emoji = {"High": "\U0001F534", "Medium": "\U0001F7E1", "Low": "\u26AA"}
    for event in events_list:
        header = (
            f"{tier_emoji.get(event['priority_tier'], '')} {event['priority_tier']} "
            f"(score {event['priority_score']}/100) -- {event['entity']}: {event['representative_title']}"
        )
        with st.expander(header):
            meta_cols = st.columns(4)
            meta_cols[0].metric("Category", event["category"])
            meta_cols[1].metric("Articles", event["article_count"])
            meta_cols[2].metric("Independent sources", event["source_count"])
            meta_cols[3].metric("Window", f"{event['start_date']} to {event['end_date']}")

            st.markdown("**Why this priority:**")
            for reason in event["priority_reasons"]:
                st.markdown(f"- {reason}")

            st.markdown("**Supporting evidence (actual stored articles):**")
            evidence_df = pd.DataFrame(event["articles"])[["title", "source", "published_at", "url"]]
            evidence_df.columns = ["Title", "Source", "Published", "URL"]
            st.dataframe(
                evidence_df, use_container_width=True, hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("URL")},
            )