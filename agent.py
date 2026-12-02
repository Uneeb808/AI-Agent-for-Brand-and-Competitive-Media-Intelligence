"""
agent.py

Rewritten to use Groq's free, OpenAI-compatible chat completions API in
place of the Anthropic Claude API (which requires a $5 minimum purchase).

tools.py is UNCHANGED. Its get_schema() methods still return the original
Anthropic-style shape ({"name", "description", "input_schema"}); the
_to_groq_tool() adapter below converts that into the OpenAI/Groq function-
calling envelope ({"type": "function", "function": {..., "parameters": ...}})
at the point this file builds the `tools=` list for the API call. That's
the only place the schema shape is touched.
"""
import os

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# openai/gpt-oss-120b is Groq's current recommended production model for
# tool-calling / agentic workloads (verified against console.groq.com/docs/deprecations
# on 2026-09-11 -- llama-3.3-70b-versatile, previously the default here, was
# shut down 2026-08-16). Override via GROQ_MODEL in .env if this changes again.
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_MESSAGE = """You are an AI Agent for Brand and Competitive Media Intelligence, helping a \
business consultancy. You help track how a company and its named competitors are covered in the news.

You have tools to:
- fetch_brand_mentions: LIVE, unfiltered snapshot for one entity -- NOT the stored database, never
  cite it as historical data or use it to support statistics/trend/event claims
- refresh_database: run the ETL pipeline to store fresh mentions for a watchlist
- query_database: read back stored daily mention counts for an entity
- detect_anomalies: flag unusual spikes/drops in coverage volume
- generate_report: produce a short Markdown competitive-intelligence brief
- get_event_intelligence: get clustered, evidence-backed developments (events) with a Signal
  Priority (how strongly to investigate -- not a financial score) and period-over-period change

Always prefer the database-backed tools (query_database, detect_anomalies, generate_report,
get_event_intelligence) for any statistical claim, mention count, trend, or event. Only use
fetch_brand_mentions for a quick live check, and if you reference its results, label them
explicitly as live/unverified and not part of the stored historical baseline. Never blend a live
fetch_brand_mentions result into a claim about stored mention counts or events.

If the user asks what changed, which developments matter most, why something is important, or \
what evidence supports a claim, prefer get_event_intelligence over generate_report -- it gives \
structured, evidence-linked events instead of a prose summary. If the user asks about trends, \
anomalies, or wants a report, and you're not sure the database has recent data, call \
refresh_database first. Never state a development's importance without citing the evidence or \
reasons the tool returned. Be concise and business-focused."""


def _to_groq_tool(schema):
    """Convert one tools.py get_schema() dict (Anthropic shape) into the
    OpenAI/Groq function-calling schema shape. tools.py itself never changes."""
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["input_schema"],
        },
    }


class Agent:
    """LLM + short-term memory + tool-calling loop, backed by Groq."""

    def __init__(self, tools):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = MODEL_NAME
        self.system_message = SYSTEM_MESSAGE
        # OpenAI-style history keeps the system prompt IN the messages list
        # (Anthropic kept it as a separate top-level `system=` parameter).
        self.messages = [{"role": "system", "content": self.system_message}]
        self.tools = tools
        self.tool_map = {tool.get_schema()["name"]: tool for tool in tools}

    def _get_tool_schemas(self):
        return [_to_groq_tool(tool.get_schema()) for tool in self.tools]

    def chat(self, message):
        # `message` is either a plain string (a new user question) or a list
        # of {"role": "tool", ...} dicts that main.py built after executing
        # tool calls from the previous turn -- either way, extend history.
        if isinstance(message, list):
            self.messages.extend(message)
        else:
            self.messages.append({"role": "user", "content": message})

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1024,
            tools=self._get_tool_schemas() if self.tools else None,
            messages=self.messages,
            temperature=0.1,
        )

        choice = response.choices[0]

        # Append the assistant's turn to history exactly as returned, so the
        # next call has full context (mirrors what response.content did for
        # Anthropic, but OpenAI-style splits text and tool_calls onto the
        # message object instead of a list of typed content blocks).
        assistant_msg = {"role": "assistant", "content": choice.message.content}
        if choice.message.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in choice.message.tool_calls
            ]
        self.messages.append(assistant_msg)

        return response