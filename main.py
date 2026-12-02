"""
main.py

Rewritten for Groq's OpenAI-compatible response shape:
  response.choices[0].message / .finish_reason / .tool_calls
in place of Anthropic's:
  response.content / .stop_reason / tool_use content blocks

tools.py, etl.py, database.py, analysis.py, and news_client.py are all
UNCHANGED -- only the parts of this loop that touch the raw API response
object needed to change; the overall "loop until no more tool calls, cap
at max_turns" structure is identical to the Anthropic version.
"""
import json

from agent import Agent
from tools import get_all_tools

# Edit this watchlist to whatever company + competitors you want to demo.
DEFAULT_ENTITIES = ["Neura Consultancy"]


def run_agent(user_input, max_turns=10):
    agent = Agent(tools=get_all_tools())
    i = 0

    while i < max_turns:
        i += 1
        print(f"\n--- Turn {i} ---")
        response = agent.chat(user_input)
        choice = response.choices[0]

        if choice.message.content:
            print(f"Agent: {choice.message.content}")

        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            tool_result_messages = []
            for tool_call in choice.message.tool_calls:
                tool_name = tool_call.function.name
                tool_input = json.loads(tool_call.function.arguments)
                print(f"  -> calling {tool_name}({tool_input})")

                tool = agent.tool_map[tool_name]
                tool_result = tool.execute(**tool_input)

                tool_result_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result, default=str),
                })
                print(f"  <- result: {str(tool_result)[:200]}")

            user_input = tool_result_messages
        else:
            return choice.message.content

    return "Max turns reached without a final answer."


if __name__ == "__main__":
    print("AI Agent for Brand and Competitive Media Intelligence")
    print(f"Watchlist: {DEFAULT_ENTITIES}")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue
        answer = run_agent(user_input)
        # run_agent() already prints "Agent: ..." internally for the final
        # turn (line 34 above) -- printing `answer` again here was a
        # confirmed duplicate of the same content, not a second response.