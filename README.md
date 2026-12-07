# FlightSense AI

Estimating a U.S. domestic flight's risk of arriving 15+ minutes late before departure, and explaining why, with a team of AI agents. MSITM unstructured-data final project, December 2026.

Team: Valentina (data, knowledge graph), Stephen (prediction model), Matthew (semantic analysis / RAG over FAA advisories), Rohan (agents, orchestration, demo).

## Layout

| Path | What it is |
|---|---|
| `02_data_clean/flights_2024_model_ready.parquet` | 92,780 flights between ATL, DFW, ORD, DEN, JFK in 2024, with weather, congestion and history features |
| `04_notebooks/flightsense_agents.py` | Agents, orchestrators (fixed, dynamic, single-LLM) and Gemini client (Rohan) |
| `05_results/rag_tools.py` | FAA advisory shorthand expansion, TF-IDF search, rule-based classifier (Matthew) |
| `05_results/cwa_2024_airport_advisories.csv` | 491 FAA Center Weather Advisories (488 after removing TEST rows) |
| `05_results/model_tools.py` + `model_feature_schema.json` + `history_rate_lookup.json` | Prediction model interface (Stephen) |
| `05_results/graph_tools.py` + `flight_graph.pkl` | Knowledge graph queries (Valentina) |
| `05_results/agent_blind_scoring_matthew.csv` | Blind grades for the 40 evaluation answers |
| `app/` | Local tester: FastAPI backend + React frontend to run the agents on any flight. See [app/README.md](app/README.md) |
| `FlightSense_handoff_for_ChatGPT.md` | In-depth project explainer, slide by slide |

## Running the local tester

See [app/README.md](app/README.md). In short: `python rebuild_model.py` once (the trained model is not committed; it is 180 MB), then start the API on port 8000 and the Vite dev server on port 5173.

## Headline results

- Random forest on schedule + history + weather: ROC-AUC 0.66, average precision 0.32 on Oct–Dec 2024 (held out).
- Weather adds the most; congestion barely helps; FAA advisory flags add little to prediction but anchor the explanations.
- Agent explanations scored 4.4–4.7 / 5 on evidence vs 1.7 for a plain LLM, at under a cent per answer.
