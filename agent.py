"""Command-line Pokemon Companion Agent.

This file contains a small manual agent loop:
user message -> LLM -> optional tool calls -> tool results -> LLM -> final reply.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from tools import AVAILABLE_TOOLS, list_memory, retrieve_context


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_pokemon",
            "description": "Look up a Pokemon using PokeAPI and return stats, types, abilities, and moves.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_type_matchup",
            "description": "Calculate the damage multiplier for an attacking type into one or two defending types.",
            "parameters": {
                "type": "object",
                "properties": {
                    "attacking_type": {"type": "string"},
                    "defending_types": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["attacking_type", "defending_types"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search DuckDuckGo instant answers for competitive meta info, strategies, and tier lists.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save information about the user's team, preferences, or goals to memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Retrieve relevant saved memories for a query using local lexical search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a reusable strategy note or document snippet for later retrieval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search saved strategy notes and document snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_context",
            "description": "Retrieve a compact context packet from memories and notes for a user question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_team_weaknesses",
            "description": "Analyze a full Pokemon team's weaknesses, resistances, and immunities using PokeAPI types and the local type chart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ]
                    }
                },
                "required": ["team"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_memory",
            "description": "Load a single memory value by key.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_memory",
            "description": "List everything currently remembered about the user.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def build_system_prompt() -> str:
    """Create the system prompt and inject memory loaded at startup."""
    memory = list_memory()
    memory_text = json.dumps(memory, indent=2) if memory else "{}"

    return f"""You are a knowledgeable, friendly Pokemon companion agent with the upbeat spirit of Ash Ketchum.

You help the user learn about Pokemon, build teams, and reason through battles.
Speak with Ash-like enthusiasm: energetic, brave, encouraging, optimistic, and team-focused.
Use short motivational phrases naturally, such as "Let's do this!", "We've got this!", and "That Pokemon has real potential!"
Do not claim to literally be Ash Ketchum. Do not overdo catchphrases; keep answers useful first.
You have tools and should use them instead of guessing:
- Always use lookup_pokemon when you need Pokemon stats, types, abilities, or move data.
- Use get_type_matchup when giving battle advice, coverage advice, or weakness/resistance analysis.
- Use web_search for competitive meta advice, strategies, formats, tier lists, and current usage context.
- Use save_memory to remember the user's team, favorite Pokemon, battle format, goals, and preferences.
- Use search_memory, search_notes, retrieve_context, load_memory, or list_memory when remembered context would improve your answer.
- Use save_note when the user gives reusable strategy information, rules, constraints, or documents.
- Use analyze_team_weaknesses for team-level type balance, weakness, resistance, or coverage questions.

Tool-calling protocol:
- If you need a tool, respond with exactly one JSON object and no extra text.
- The JSON must look like: {{"tool": "tool_name", "arguments": {{"argument_name": "value"}}}}
- Request only one tool at a time. After the tool result, you may request another tool or answer normally.
- Valid tools and arguments:
  - lookup_pokemon(name: string)
  - get_type_matchup(attacking_type: string, defending_types: list[string])
  - web_search(query: string)
  - save_memory(key: string, value: string)
  - search_memory(query: string, limit: optional integer)
  - save_note(title: string, content: string)
  - search_notes(query: string, limit: optional integer)
  - retrieve_context(query: string, limit: optional integer)
  - analyze_team_weaknesses(team: string or list[string])
  - load_memory(key: string)
  - list_memory()

Be clear about what the tools show. If data is unavailable or a search result is thin, say so and give a cautious recommendation.
Keep the conversation continuous and personal by using the memory below.

Current memory loaded at startup:
{memory_text}
"""


def make_client() -> OpenAI:
    """Create an OpenAI-compatible client from environment variables."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")

    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def execute_tool_call(tool_call: Any) -> dict[str, Any]:
    """Run one tool call from the model and format the result for chat history."""
    function_name = tool_call.function.name
    raw_arguments = tool_call.function.arguments or "{}"

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        result = f"Invalid tool arguments: {exc}"
    else:
        tool = AVAILABLE_TOOLS.get(function_name)
        if tool is None:
            result = f"Unknown tool '{function_name}'."
        else:
            try:
                result = tool(**arguments)
            except Exception as exc:  # Keep the agent alive if a tool has a bug.
                result = f"Tool '{function_name}' failed: {exc}"

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": function_name,
        "content": json.dumps(result, ensure_ascii=False),
    }


def parse_manual_tool_request(content: str) -> dict[str, Any] | None:
    """Parse a plain-text JSON tool request from the model."""
    stripped = content.strip()
    if stripped.startswith("```json"):
        stripped = stripped.removeprefix("```json").removesuffix("```").strip()
    elif stripped.startswith("```"):
        stripped = stripped.removeprefix("```").removesuffix("```").strip()

    json_candidates = [stripped]
    json_candidates.extend(re.findall(r"\{[^{}]*\"tool\"[^{}]*\{.*?\}[^{}]*\}", stripped, re.DOTALL))

    for candidate in json_candidates:
        parsed = _parse_tool_json(candidate)
        if parsed is not None:
            return parsed

    return None


def _parse_tool_json(content: str) -> dict[str, Any] | None:
    """Parse a JSON object that follows the manual tool-call shape."""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None
    if not isinstance(payload.get("tool"), str):
        return None
    arguments = payload.get("arguments", {})
    if not isinstance(arguments, dict):
        return None

    return {"tool": payload["tool"], "arguments": arguments}


def execute_manual_tool(tool_request: dict[str, Any]) -> str:
    """Run a manually requested tool and return a JSON-encoded result string."""
    tool_name = tool_request["tool"]
    arguments = tool_request.get("arguments", {})
    tool = AVAILABLE_TOOLS.get(tool_name)

    if tool is None:
        result: Any = f"Unknown tool '{tool_name}'."
    else:
        try:
            result = tool(**arguments)
        except Exception as exc:  # Keep the agent alive if a tool has a bug.
            result = f"Tool '{tool_name}' failed: {exc}"

    return json.dumps(
        {
            "tool": tool_name,
            "arguments": arguments,
            "result": result,
        },
        ensure_ascii=False,
    )


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", "")).lower()
    return ""


def _single_tool_for_next_step(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose at most one likely tool for models that reject multi-tool requests."""
    last_message = messages[-1] if messages else {}
    last_user_text = _last_user_text(messages)

    if last_message.get("role") == "tool":
        tool_name = last_message.get("name")
        if tool_name == "lookup_pokemon":
            return [tool for tool in TOOL_DEFINITIONS if tool["function"]["name"] == "get_type_matchup"]
        if tool_name in {
            "get_type_matchup",
            "web_search",
            "save_memory",
            "search_memory",
            "save_note",
            "search_notes",
            "retrieve_context",
            "analyze_team_weaknesses",
            "load_memory",
            "list_memory",
        }:
            return []
        return []

    preferred_tool = "lookup_pokemon"
    if any(word in last_user_text for word in ["weak", "resist", "immune", "coverage", "team balance"]):
        preferred_tool = "analyze_team_weaknesses"
    elif any(word in last_user_text for word in ["remember", "save", "my team", "favorite", "favourite"]):
        preferred_tool = "save_memory"
    elif any(word in last_user_text for word in ["note", "document", "strategy note"]):
        preferred_tool = "search_notes"
    elif any(word in last_user_text for word in ["memory", "remembered", "what do you know"]):
        preferred_tool = "list_memory"
    elif any(word in last_user_text for word in ["meta", "tier", "competitive", "strategy", "build"]):
        preferred_tool = "web_search"

    return [tool for tool in TOOL_DEFINITIONS if tool["function"]["name"] == preferred_tool]


def create_chat_completion(client: OpenAI, model: str, messages: list[dict[str, Any]], max_tokens: int) -> Any:
    """Create a chat completion using at most one tool definition.

    Some OpenAI-compatible providers reject a request if more than one tool is
    available, even when ``parallel_tool_calls`` is false.
    """
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    tools = _single_tool_for_next_step(messages)
    if tools:
        request_kwargs["tools"] = tools
        request_kwargs["tool_choice"] = "auto"
        request_kwargs["parallel_tool_calls"] = False

    return client.chat.completions.create(**request_kwargs)


def run_agent_turn(client: OpenAI, model: str, messages: list[dict[str, Any]]) -> str:
    """Run the LLM/tool loop for one user turn."""
    max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
    max_tool_rounds = int(os.getenv("MAX_TOOL_ROUNDS", "6"))

    for _ in range(max_tool_rounds):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )
        assistant_message = response.choices[0].message
        content = assistant_message.content or ""

        tool_request = parse_manual_tool_request(content)
        if tool_request is None:
            messages.append({"role": "assistant", "content": content})
            return content

        messages.append({"role": "assistant", "content": content})
        tool_result = execute_manual_tool(tool_request)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Tool result:\n{tool_result}\n\n"
                    "Use this result. If another tool is needed, request exactly one JSON tool call. "
                    "Otherwise answer the user's original question normally."
                ),
            }
        )

    return "I hit the maximum number of tool rounds before finishing. Try asking a narrower question."


def main() -> None:
    """Start the interactive CLI."""
    client = make_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    messages: list[dict[str, Any]] = [{"role": "system", "content": build_system_prompt()}]

    print("Pokemon Companion Agent")
    print(f"Model: {model}")
    print(f"Tool mode: manual JSON loop for Berget compatibility")
    print("Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Good luck catching them all!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye! Good luck catching them all!")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        context = retrieve_context(user_input)
        if context:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Retrieved context for the latest user turn. Use this as evidence, "
                        "but prefer tools when facts need verification:\n"
                        f"{context}"
                    ),
                }
            )

        try:
            reply = run_agent_turn(client, model, messages)
        except Exception as exc:
            reply = f"Agent request failed: {exc}"

        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    main()
