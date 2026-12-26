# AI Data Analyst — Dynamic Agentic RAG

The previous single-file application, reorganized into Python modules.
The UI, TCS GenAI Lab endpoints, report generation, visualization and chat workflows are preserved.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `GENAI_API_KEY` to your **TCS GenAI Lab** API key. If you already have an existing .env with the key, copy it into this project's root instead. Then start:

```powershell
python -m streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate` and create the environment file with `cp .env.example .env`.

## Architecture

1. Upload a CSV in the sidebar.
2. Infer data types and profile the dataset.
3. `agents/rag_builder.py` asks GPT-4o to choose a bounded indexing plan.
4. The agent validates and executes local summary, group, time-series, row and text tools. It may revise the plan once after inspecting actual coverage.
5. The selected lexical, semantic or hybrid index is created and stored in Streamlit session state. An embedding failure falls back to lexical search.
6. The same index feeds the EDA report, chart planner and chatbot.
7. A different CSV invalidates the previous index and chat state.

## Layout

- `app.py` — Streamlit page, upload workflow and tabs
- `config.py` — environment, API endpoints and model settings
- `agents/rag_builder.py` — dynamic RAG planning and execution
- `rag/` — index limits, text chunks, embeddings and retrieval
- `analytics/` — schema, EDA, visualizations and PDF reports
- `services/` — API client factories and grounded chat
- `ui/styles.css` — original interface styles
- `tests/` — offline test coverage for the agent engine

## Offline tests

```bash
python -m unittest discover -s tests -v
```

Tests simulate the planner and embedding provider. They do not require a TCS key or make live API requests.

## Notes

- The agent has at most 1,000 index chunks; large datasets may have sampled rather than complete row coverage. Coverage metadata accompanies retrieval. Dataset snapshots and EDA statistics use the full uploaded CSV.
- The original application disabled SSL verification for corporate compatibility. This behavior is retained by default, but for production configure trusted TLS certificates and set `GENAI_VERIFY_SSL=true`.
- API clients are initialized lazily; embedding functions now use their injected client rather than a global client. No additional agent framework is needed.
- Uploads and prompts may contain CSV data sent to your configured TCS GenAI Lab endpoint. Use only data you are authorized to process.
