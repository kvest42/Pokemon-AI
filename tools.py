"""Tool implementations for the Pokemon Companion Agent."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from type_chart import TYPE_CHART, TYPES


MEMORY_PATH = Path(__file__).with_name("memory.json")
NOTES_PATH = Path(__file__).with_name("notes.json")
CACHE_PATH = Path(__file__).with_name("pokemon_cache.json")
POKEAPI_BASE_URL = "https://pokeapi.co/api/v2"
DUCKDUCKGO_URL = "https://api.duckduckgo.com/"
REQUEST_TIMEOUT = 12


def _read_memory() -> dict[str, str]:
    if not MEMORY_PATH.exists():
        MEMORY_PATH.write_text("{}", encoding="utf-8")
        return {}

    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

    if not isinstance(data, dict):
        return {}
    return {str(key): str(value) for key, value in data.items()}


def _write_memory(data: dict[str, str]) -> None:
    MEMORY_PATH.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        path.write_text("{}", encoding="utf-8")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_dict(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


def _rank_text_records(query: str, records: list[tuple[str, str]], limit: int) -> list[tuple[int, str, str]]:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    ranked: list[tuple[int, str, str]] = []
    for key, value in records:
        haystack = f"{key} {value}"
        tokens = _tokenize(haystack)
        overlap = query_tokens & tokens
        if not overlap:
            continue
        score = len(overlap) * 3
        score += sum(1 for token in query_tokens if token in haystack.lower())
        ranked.append((score, key, value))

    return sorted(ranked, reverse=True)[:limit]


def _get_pokemon_data(name: str) -> dict[str, Any] | str:
    normalized_name = quote(name.strip().lower().replace(" ", "-"))
    if not normalized_name:
        return "Please provide a Pokemon name."

    cache = _read_json_dict(CACHE_PATH)
    if normalized_name in cache:
        cached = cache[normalized_name]
        if isinstance(cached, dict):
            return cached

    try:
        response = requests.get(
            f"{POKEAPI_BASE_URL}/pokemon/{normalized_name}",
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return f"PokeAPI request failed: {exc}"

    if response.status_code == 404:
        return f"I could not find a Pokemon named '{name}'. Check the spelling or try another form name."

    try:
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        return f"Could not read PokeAPI response: {exc}"

    cache[normalized_name] = data
    _write_json_dict(CACHE_PATH, cache)
    return data


def lookup_pokemon(name: str) -> str:
    """Look up a Pokemon in the PokeAPI and return a clean summary."""
    data = _get_pokemon_data(name)
    if isinstance(data, str):
        return data

    pokemon_name = data["name"].replace("-", " ").title()
    types = [entry["type"]["name"] for entry in data.get("types", [])]
    abilities = [
        f"{entry['ability']['name'].replace('-', ' ')}"
        f"{' (hidden)' if entry.get('is_hidden') else ''}"
        for entry in data.get("abilities", [])
    ]
    stats = {
        entry["stat"]["name"].replace("-", " "): entry["base_stat"]
        for entry in data.get("stats", [])
    }
    moves = _select_top_moves(data.get("moves", []))

    return "\n".join(
        [
            f"Name: {pokemon_name}",
            f"Types: {', '.join(types) if types else 'unknown'}",
            f"Abilities: {', '.join(abilities) if abilities else 'unknown'}",
            "Base stats: "
            + ", ".join(f"{stat}: {value}" for stat, value in stats.items()),
            f"Top/sample moves: {', '.join(moves) if moves else 'unknown'}",
        ]
    )


def _select_top_moves(moves: list[dict[str, Any]], limit: int = 12) -> list[str]:
    """Pick useful-looking moves from the noisy PokeAPI move list."""
    preferred: list[tuple[int, str]] = []
    fallback: list[str] = []

    for move_entry in moves:
        move_name = move_entry.get("move", {}).get("name", "").replace("-", " ")
        if not move_name:
            continue
        fallback.append(move_name)

        for detail in move_entry.get("version_group_details", []):
            method = detail.get("move_learn_method", {}).get("name")
            level = detail.get("level_learned_at", 0)
            version = detail.get("version_group", {}).get("name", "")
            if method == "level-up" and level:
                score = level
                if version in {"scarlet-violet", "sword-shield", "ultra-sun-ultra-moon"}:
                    score += 100
                preferred.append((score, move_name))

    seen: set[str] = set()
    ordered = [name for _, name in sorted(preferred, reverse=True)]
    ordered.extend(fallback)

    result = []
    for move_name in ordered:
        if move_name not in seen:
            seen.add(move_name)
            result.append(move_name)
        if len(result) >= limit:
            break
    return result


def get_type_matchup(attacking_type: str, defending_types: list[str]) -> str:
    """Calculate the damage multiplier for one attacking type into defender types."""
    attack = attacking_type.strip().lower()
    defenders = [defender.strip().lower() for defender in defending_types if defender.strip()]

    if attack not in TYPE_CHART:
        return f"Unknown attacking type '{attacking_type}'. Valid types: {', '.join(TYPES)}."
    if not defenders:
        return "Please provide at least one defending type."

    multiplier = 1.0
    details = []
    for defender in defenders:
        if defender not in TYPE_CHART[attack]:
            return f"Unknown defending type '{defender}'. Valid types: {', '.join(TYPES)}."
        single_multiplier = TYPE_CHART[attack][defender]
        multiplier *= single_multiplier
        details.append(f"{attack} vs {defender}: {single_multiplier}x")

    return f"Total multiplier: {multiplier:g}x ({'; '.join(details)})"


def web_search(query: str) -> str:
    """Search DuckDuckGo Instant Answer for competitive Pokemon info."""
    if not query.strip():
        return "Please provide a search query."

    try:
        response = requests.get(
            DUCKDUCKGO_URL,
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        return f"DuckDuckGo search failed: {exc}"

    parts: list[str] = []
    abstract = data.get("AbstractText")
    abstract_url = data.get("AbstractURL")
    if abstract:
        parts.append(f"Abstract: {abstract}" + (f"\nSource: {abstract_url}" if abstract_url else ""))

    for result in data.get("Results", [])[:3]:
        text = result.get("Text")
        url = result.get("FirstURL")
        if text:
            parts.append(f"Result: {text}" + (f"\nSource: {url}" if url else ""))

    related = _flatten_related_topics(data.get("RelatedTopics", []))
    for item in related[:5]:
        parts.append(item)

    if not parts:
        return "No useful DuckDuckGo instant-answer results found. Try a more specific query."

    return "\n\n".join(parts)


def _flatten_related_topics(topics: list[dict[str, Any]]) -> list[str]:
    items: list[str] = []
    for topic in topics:
        if "Topics" in topic:
            items.extend(_flatten_related_topics(topic.get("Topics", [])))
            continue
        text = topic.get("Text")
        url = topic.get("FirstURL")
        if text:
            items.append(f"Related: {text}" + (f"\nSource: {url}" if url else ""))
    return items


def search_memory(query: str, limit: int = 5) -> str:
    """Retrieve relevant saved memories using lightweight lexical ranking."""
    memory = _read_memory()
    ranked = _rank_text_records(query, list(memory.items()), limit)
    if not ranked:
        return "No relevant memories found."
    return "\n".join(f"- {key}: {value}" for _, key, value in ranked)


def save_note(title: str, content: str) -> str:
    """Save an IR note that can be retrieved later by title or content."""
    clean_title = title.strip()
    if not clean_title:
        return "Note title cannot be empty."
    notes = _read_json_dict(NOTES_PATH)
    notes[clean_title] = content.strip()
    _write_json_dict(NOTES_PATH, notes)
    return f"Saved note '{clean_title}'."


def search_notes(query: str, limit: int = 5) -> str:
    """Search user-created notes as a small local document collection."""
    notes = {str(key): str(value) for key, value in _read_json_dict(NOTES_PATH).items()}
    ranked = _rank_text_records(query, list(notes.items()), limit)
    if not ranked:
        return "No relevant notes found."
    return "\n".join(f"- {key}: {value}" for _, key, value in ranked)


def retrieve_context(query: str, limit: int = 6) -> str:
    """Build a compact context packet from memory and notes for a user turn."""
    records: list[tuple[str, str]] = []
    records.extend((f"memory:{key}", value) for key, value in _read_memory().items())
    records.extend(
        (f"note:{key}", str(value)) for key, value in _read_json_dict(NOTES_PATH).items()
    )
    ranked = _rank_text_records(query, records, limit)
    if not ranked:
        return ""
    return "\n".join(f"- {key}: {value}" for _, key, value in ranked)


def analyze_team_weaknesses(team: str | list[str]) -> str:
    """Analyze team-wide weaknesses and resistances using retrieved Pokemon types."""
    names = _normalize_team(team)
    if not names:
        return "Please provide a team as names separated by commas."

    pokemon_rows: list[tuple[str, list[str]]] = []
    errors: list[str] = []
    for name in names[:6]:
        data = _get_pokemon_data(name)
        if isinstance(data, str):
            errors.append(f"{name}: {data}")
            continue
        pokemon_name = data["name"].replace("-", " ").title()
        pokemon_types = [entry["type"]["name"] for entry in data.get("types", [])]
        pokemon_rows.append((pokemon_name, pokemon_types))

    if not pokemon_rows:
        detail = "\n".join(f"- {error}" for error in errors)
        return "I could not retrieve type data for any Pokemon on that team." + (
            f"\nLookup issues:\n{detail}" if detail else ""
        )

    weak_to: dict[str, list[str]] = defaultdict(list)
    resists: dict[str, list[str]] = defaultdict(list)
    immune_to: dict[str, list[str]] = defaultdict(list)

    for pokemon_name, defending_types in pokemon_rows:
        for attack_type in TYPES:
            multiplier = 1.0
            for defending_type in defending_types:
                multiplier *= TYPE_CHART[attack_type][defending_type]
            if multiplier == 0:
                immune_to[attack_type].append(pokemon_name)
            elif multiplier > 1:
                weak_to[attack_type].append(f"{pokemon_name} ({multiplier:g}x)")
            elif multiplier < 1:
                resists[attack_type].append(f"{pokemon_name} ({multiplier:g}x)")

    weakness_counts = Counter({attack_type: len(names) for attack_type, names in weak_to.items()})
    pressure_points = [
        f"{attack_type}: {count} weak"
        for attack_type, count in weakness_counts.most_common()
        if count >= 2
    ]

    lines = [
        "Team type profile:",
        *[f"- {name}: {', '.join(types)}" for name, types in pokemon_rows],
        "",
        "Main pressure points:",
        *(f"- {item}" for item in pressure_points[:8]),
    ]
    if not pressure_points:
        lines.append("- No attacking type hits two or more team members super effectively.")

    lines.extend(["", "Coverage detail:"])
    for attack_type in TYPES:
        if attack_type in weak_to or attack_type in resists or attack_type in immune_to:
            parts = []
            if attack_type in weak_to:
                parts.append(f"weak: {', '.join(weak_to[attack_type])}")
            if attack_type in resists:
                parts.append(f"resist: {', '.join(resists[attack_type])}")
            if attack_type in immune_to:
                parts.append(f"immune: {', '.join(immune_to[attack_type])}")
            lines.append(f"- {attack_type}: {'; '.join(parts)}")

    if errors:
        lines.extend(["", "Lookup issues:", *[f"- {error}" for error in errors]])

    return "\n".join(lines)


def _normalize_team(team: str | list[str]) -> list[str]:
    if isinstance(team, list):
        raw_names = [str(item) for item in team]
    else:
        raw_names = re.split(r"[,;\n]+", team)
    return [name.strip() for name in raw_names if name.strip()]


def save_memory(key: str, value: str) -> str:
    """Save a key-value pair to local memory.json."""
    clean_key = key.strip()
    if not clean_key:
        return "Memory key cannot be empty."

    memory = _read_memory()
    memory[clean_key] = value
    _write_memory(memory)
    return f"Saved memory '{clean_key}'."


def load_memory(key: str) -> str | None:
    """Load a value from memory.json by key, or return None if missing."""
    return _read_memory().get(key.strip())


def list_memory() -> dict[str, str]:
    """Return all current memory keys and values."""
    return _read_memory()


AVAILABLE_TOOLS = {
    "lookup_pokemon": lookup_pokemon,
    "get_type_matchup": get_type_matchup,
    "web_search": web_search,
    "search_memory": search_memory,
    "save_note": save_note,
    "search_notes": search_notes,
    "retrieve_context": retrieve_context,
    "analyze_team_weaknesses": analyze_team_weaknesses,
    "save_memory": save_memory,
    "load_memory": load_memory,
    "list_memory": list_memory,
}
