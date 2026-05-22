# Pokemon Companion Agent

A command-line Pokemon companion agent that uses an OpenAI-compatible chat model plus information retrieval tools. It can look up Pokemon data from PokeAPI, calculate type matchups locally, search DuckDuckGo instant answers for competitive context, remember your team or preferences, search saved notes, and analyze full-team type balance.

The agent loop is written manually without LangChain so it is easy to read and extend.

## What Makes This an IR Agent?

The project is not only a chatbot. It improves the model's context through several retrieval and action tools:

- `memory.json` stores persistent user facts such as favorite Pokemon, team ideas, goals, and preferred battle format.
- `search_memory` retrieves relevant memories with lightweight lexical ranking instead of always injecting every saved fact.
- `notes.json`, `save_note`, and `search_notes` form a small local document collection for reusable strategy notes or assignment-specific knowledge.
- `retrieve_context` runs before each user turn and injects a compact evidence packet from memory and notes.
- `lookup_pokemon` retrieves external structured Pokemon data from PokeAPI and caches responses in `pokemon_cache.json`.
- `analyze_team_weaknesses` combines retrieved Pokemon types with the local type chart to produce a deterministic team weakness/resistance profile.
- `web_search` retrieves current public context from DuckDuckGo instant answers when the model needs meta or strategy information.

The more novel part is the team analysis action: it acts as retrieval-augmented reasoning. The agent gathers structured context for each team member, computes weaknesses and resistances outside the language model, and then lets the model explain the evidence in natural language.

## Install

```bash
cd pokemon-agent
pip install -r requirements.txt
```

Python 3.10 or newer is recommended.

## Configure

Create a `.env` file in this directory:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://your-berget-ai-compatible-endpoint.example/v1
OPENAI_MODEL=your-model-name
OPENAI_MAX_TOKENS=1000
```

`OPENAI_BASE_URL` is optional. If you leave it unset, the OpenAI Python SDK uses the default OpenAI API endpoint.

`OPENAI_MODEL` is optional and defaults to `gpt-4o`.

`OPENAI_MAX_TOKENS` is optional and defaults to `1000`. This keeps smaller OpenAI-compatible models from requesting more output than their context window allows.

For Berget AI, use the base URL and model name provided by your Berget AI cloud service.

## Run

```bash
python agent.py
```

Then chat normally. Type `exit` or `quit` to leave.

The first PokeAPI lookup for a Pokemon requires network access. Later lookups can reuse `pokemon_cache.json`.

## Example Prompts

- `Look up Garchomp and tell me what role it usually plays.`
- `My team is Charizard, Gyarados, Gengar, Ferrothorn, Garchomp, and Sylveon. Remember it.`
- `What is my team weak to? Use type matchups.`
- `Search for current competitive advice for Kingambit and suggest teammates.`
- `Save a note called rain teams: Pelipper sets rain and Swift Swim sweepers exploit it.`
- `Search my notes for rain team advice.`
- `Analyze this team: Gulpin, Ditto, Milotic, Volcarona, Metagross, Terrakion.`


## Project Files

- `agent.py` - main CLI and manual agent loop
- `tools.py` - PokeAPI, DuckDuckGo, memory, notes, retrieval, and matchup tools
- `type_chart.py` - complete 18-type matchup chart
- `memory.json` - local persistent memory, created/updated automatically
- `notes.json` - local note/document store for retrieval
- `pokemon_cache.json` - optional generated cache for retrieved PokeAPI responses
- `requirements.txt` - Python dependencies
- `REPORT.md` - short academic report template for the assignment submission

## Extending the Agent

Add a new retrieval/action tool in `tools.py`, register it in `AVAILABLE_TOOLS`, then describe it in `TOOL_DEFINITIONS` and the system prompt in `agent.py`. Tools return plain strings or JSON-serializable values so the manual loop stays provider-compatible.
