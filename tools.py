"""
tools.py

get_schema()/execute() interface convention adapted from Leonie Monigatti's
CalculatorTool: https://www.leoniemonigatti.com/blog/ai-agent-from-scratch-in-python.html
(the calculator math itself is not used -- only the two-method shape and the
{"result": ...} / {"error": ...} return convention.)

All 5 class bodies below are new, wrapping news_client.py / etl.py / database.py / analysis.py.
"""
import os

from analysis import detect_anomalies, generate_report
from database import daily_counts
from etl import refresh
from events import get_event_intelligence
from news_client import NewsAPIExtractService


class FetchMentionsTool:
    def get_schema(self):
        return {
            "name": "fetch_brand_mentions",
            "description": (
                "Fetch a LIVE, unfiltered snapshot of recent NewsAPI results for a single entity. "
                "This is NOT the historical database -- results are not relevance-filtered and are "
                "NOT part of the stored baseline. Never cite these as stored/historical mentions, "
                "never use them to support mention-count/trend/event statistics, and always label "
                "them as live/unverified if you mention them. Prefer refresh_database + "
                "query_database/get_event_intelligence for anything statistical or evidence-based."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Company/brand/competitor name to search for"}
                },
                "required": ["entity"],
            },
        }

    def execute(self, entity):
        try:
            df = NewsAPIExtractService(entity=entity, api_key=os.getenv("NEWSAPI_KEY")).extract()
            return {
                "result": {
                    "source": "LIVE_FETCH_NOT_IN_DATABASE",
                    "warning": "Unfiltered live NewsAPI results, NOT the stored historical baseline. "
                               "Do not present as historical data or use for statistics/event claims.",
                    "articles": df.head(10).to_dict(orient="records"),
                }
            }
        except Exception as e:
            return {"error": str(e)}


class RefreshDatabaseTool:
    def get_schema(self):
        return {
            "name": "refresh_database",
            "description": (
                "Run the ETL pipeline to pull fresh news mentions for a watchlist of entities "
                "and store them in the database. Run this before query_database, "
                "detect_anomalies, or generate_report if the data might be stale."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of company/brand/competitor names to refresh",
                    }
                },
                "required": ["entities"],
            },
        }

    def execute(self, entities):
        try:
            return {"result": refresh(entities, api_key=os.getenv("NEWSAPI_KEY"))}
        except Exception as e:
            return {"error": str(e)}


class QueryDatabaseTool:
    def get_schema(self):
        return {
            "name": "query_database",
            "description": "Query stored mention history for an entity, returning daily mention counts.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Entity to query"},
                    "days": {"type": "integer", "description": "How many days back to look (default 14)"},
                },
                "required": ["entity"],
            },
        }

    def execute(self, entity, days=14):
        try:
            df = daily_counts(entity=entity, days=days)
            return {"result": df.to_dict(orient="records")}
        except Exception as e:
            return {"error": str(e)}


class DetectAnomaliesTool:
    def get_schema(self):
        return {
            "name": "detect_anomalies",
            "description": "Detect unusual spikes or drops in daily mention volume for a list of tracked entities.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of entities to check",
                    }
                },
                "required": ["entities"],
            },
        }

    def execute(self, entities):
        try:
            return {"result": detect_anomalies(entities)}
        except Exception as e:
            return {"error": str(e)}


class GenerateReportTool:
    def get_schema(self):
        return {
            "name": "generate_report",
            "description": "Generate a short Markdown competitive-intelligence brief for the tracked watchlist.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of entities to include in the report",
                    }
                },
                "required": ["entities"],
            },
        }

    def execute(self, entities):
        try:
            return {"result": generate_report(entities)}
        except Exception as e:
            return {"error": str(e)}


class GetEventIntelligenceTool:
    def get_schema(self):
        return {
            "name": "get_event_intelligence",
            "description": (
                "Get clustered, evidence-backed competitor developments (events) for a watchlist, "
                "each with a Signal Priority (how strongly it deserves investigation -- NOT a "
                "financial or business-impact score) and the reasons behind that priority, plus "
                "period-over-period change in coverage (current 7 days vs. previous 7 days, including "
                "categories that are newly appearing or have disappeared). Use this for questions like "
                "'what changed recently', 'highest-priority developments', 'why does this matter', "
                "'what evidence supports this', or 'which company changed the most'."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of entities to analyze",
                    },
                    "days": {
                        "type": "integer",
                        "description": "Lookback window in days for clustering events (default 30)",
                    },
                },
                "required": ["entities"],
            },
        }

    def execute(self, entities, days=30):
        try:
            return {"result": get_event_intelligence(entities, days=days, period_days=7)}
        except Exception as e:
            return {"error": str(e)}


def get_all_tools():
    return [
        FetchMentionsTool(),
        RefreshDatabaseTool(),
        QueryDatabaseTool(),
        DetectAnomaliesTool(),
        GenerateReportTool(),
        GetEventIntelligenceTool(),
    ]


if __name__ == "__main__":
    # Quick manual smoke test: python tools.py (no API keys needed for this part)
    for tool in get_all_tools():
        print(tool.get_schema()["name"], "->", tool.get_schema()["description"][:60], "...")