# FlightSense AI — local tester

A small React page plus a local Python API around Rohan's agents (`flightsense_agents.py`).

- **Ask the agents:** pick a flight, choose Fixed, Dynamic or Single LLM, then see the probability, risk level, key factors, explanation, the actual outcome and what each agent returned.
- **Advisory search:** Matthew's `search_docs` and `classify_report` on the 488 FAA advisories. This works with nothing else installed.

## 1. Put the team files in place (from Google Drive)

Copy these from the Drive folder "Final Unstructured Project 2026" into `final_project`, using the same folder names:

```
final_project/
├─ 02_data_clean/flights_2024_model_ready.parquet   ← required to ask the agents
├─ 04_notebooks/flightsense_agents.py               ← newest agent code (Drive version beats the old copy in 05_results)
└─ 05_results/
   ├─ rag_tools.py, cwa_2024_airport_advisories.csv  (already here)
   ├─ model_tools.py  + any model file it loads (.pkl/.joblib)   ← Stephen's model
   └─ graph_tools.py  + flight_graph.pkl                         ← Valentina's graph
```

Stephen's `model_tools.py` also needs `model_feature_schema.json`, `history_rate_lookup.json` and `delay_model.joblib` beside it. The shared Drive no longer has `delay_model.joblib` (only a newer `recent_history_delay_model.joblib`, which needs features the data doesn't have). Rebuild a stand-in from the parquet with Stephen's schema:

```powershell
cd C:\Users\Owner\Desktop\MSITM\unstruct_data\final_project\app\backend
pip install "scikit-learn==1.6.1" joblib networkx pyarrow
python rebuild_model.py
```

It trains on Jan–Sep only and reports test metrics (about 0.66 ROC-AUC, matching the slides). Probabilities are close to, not identical with, the slide numbers.

Missing files don't crash anything; the page's status bar shows what's connected:
- Without `model_tools.py` or its model files, the probability is blank and the prediction agent reports an error.
- Without the graph files, the graph agent is skipped.

## 2. Start the API (terminal 1)

```powershell
cd C:\Users\Owner\Desktop\MSITM\unstruct_data\final_project\app\backend
pip install fastapi uvicorn pandas pyarrow scikit-learn
python -m uvicorn server:app --port 8000
```

## 3. Start the page (terminal 2)

```powershell
cd C:\Users\Owner\Desktop\MSITM\unstruct_data\final_project\app\frontend
npm install
npm run dev
```

Open http://localhost:5173

## Hosting: Vercel (page) + Render (API)

The React page can live on Vercel, but the Python API cannot (it needs the parquet, scikit-learn and a 70–180 MB model). Host the API on Render and point the page at it.

**Render** (API): New → Blueprint → pick this repo. `render.yaml` at the repo root installs `app/backend/requirements.txt`, runs `rebuild_model.py` (150 trees to fit the free tier) and starts uvicorn. Copy the service URL, e.g. `https://flightsense-api.onrender.com`. Free instances sleep after 15 min idle; the first request then takes about a minute.

**Vercel** (page): in the project settings set **Root Directory = `app/frontend`** (the repo root has no site, which is why a root deploy 404s). Add the environment variable **`VITE_API_URL`** = the Render URL (no trailing slash) and redeploy. `app/frontend/vercel.json` sets the Vite build and SPA rewrite.

CORS: the API already allows any `*.vercel.app` origin plus whatever is in `FLIGHTSENSE_CORS` (comma-separated).

## 4. Optional: turn on Gemini (Dynamic and Single-LLM modes)

Your Google account needs the Vertex AI User role on the `flightsense-ai` project. Ask Rohan or Stephen for it. Then:

```powershell
pip install google-genai
gcloud auth application-default login
$env:FLIGHTSENSE_LLM = "1"
python -m uvicorn server:app --port 8000
```

- Each Gemini question costs about $0.002–0.006 from the team's $25.
- Fixed mode with Gemini off is free; it uses Rohan's rule-based write-up.
