# FlightSense AI — Handoff (Dec 7, 2026)

For whoever picks this up next (Matthew, a teammate, or an AI assistant). Covers what exists, where it runs, how to drive the agents on the hosted page, and what is still open. For the project itself (research questions, data, model, agents, results) read `FlightSense_handoff_for_ChatGPT.md`.

---

## 1. What exists

| Thing | Where | State |
|---|---|---|
| Code repo | https://github.com/MatthewEvWalker/flightsense_agents (public, branch `main`) | Pushed; 2 commits |
| Hosted page | https://flightsenseagents.vercel.app | Needs Root Directory + `VITE_API_URL` (section 3) |
| Hosted API | Render, from `render.yaml` | Not created yet |
| Local tester | `app/backend` (FastAPI, :8000) + `app/frontend` (Vite React, :5173) | Working end to end on Matthew's PC |
| Team deck | `FlightSense AI (2).pptx` on Drive / Downloads | Final numbers in; slide 12 still says "only 5 thunderstorm advisories" (should be 44 of 488) |
| Team Drive | "Final Unstructured Project 2026", folder id `17WKyEqK2h2Vz9x35kd2RB5a3En9GGRd8` | Source of truth for teammates' files |
| Colab demo notebook | `04_notebooks/04_agents_demo.ipynb` on Drive | "Run all" is blocked (shared notebook); run cells with Shift+Enter |

### Repo layout

```
02_data_clean/flights_2024_model_ready.parquet   92,780 flights, 57 columns (5 MB)
04_notebooks/flightsense_agents.py               Rohan's agents + orchestrators (current version)
05_results/
  rag_tools.py                                    Matthew: FAA shorthand expansion, TF-IDF search, classifier
  cwa_2024_airport_advisories.csv                 491 advisories (488 after TEST rows dropped)
  model_tools.py, model_feature_schema.json,
  history_rate_lookup.json                        Stephen's model interface (model file NOT in repo, see 2b)
  graph_tools.py, flight_graph.pkl                Valentina's knowledge graph
  agent_blind_scoring_matthew.csv                 Matthew's 40 blind grades
  flightsense_agents.py                           STALE Dec 4 copy; ignore (04_notebooks wins)
app/
  backend/server.py                               API: /api/status, /api/flights, /api/ask, /api/advisories
  backend/rebuild_model.py                        Retrains delay_model.joblib from the schema
  backend/requirements.txt
  frontend/                                       React page (src/App.jsx, App.css), vercel.json
  README.md                                       Local + hosting setup
render.yaml                                       Render blueprint for the API
FlightSense_handoff_for_ChatGPT.md                Full project explainer
```

## 2. Things you must know

**a. Gemini is off by default.** The API starts with `FLIGHTSENSE_LLM=0`. In that state only **Fixed** mode works, using Rohan's rule-based template write-up; the question text is ignored and the flight pick drives everything. Dynamic and Single-LLM modes return "This mode needs Gemini". Turning it on needs Vertex AI access on project `flightsense-ai` for the Google account running the API, `pip install google-genai`, `gcloud auth application-default login`, then `FLIGHTSENSE_LLM=1`. On Render that means a service-account JSON in an env var, which is not set up.

**b. `delay_model.joblib` is not on Drive and not in the repo.** Drive only has `recent_history_delay_model.joblib`, a newer experiment that needs 7-day/28-day features the data doesn't have; `model_tools.py` can't use it. `app/backend/rebuild_model.py` retrains the schema model (random forest, 24 "plus_weather" features, Jan–Sep only, prior-day history rates). Metrics match the slides (ROC-AUC 0.664 vs 0.66, AP 0.322 vs 0.32); single-flight probabilities are 1–2 points lower (UA1778 23.9% vs 25.2%, AA328 7.9% vs 10.2%). The file is 182 MB at 400 trees, so it is gitignored; Render builds it with `RF_TREES=150`.

**c. scikit-learn must be 1.6.1** to unpickle Stephen's models (`requirements.txt` pins it).

**d. Rohan's Colab will hit the same missing-model error** on the prediction agent if run live. Stephen should re-upload the original `delay_model.joblib` to Drive `05_results`.

**e. Risk cutoffs** in the current `flightsense_agents.py`: low < 20%, moderate 20–30%, high ≥ 30%. Matches the slides.

**f. The semantic agent returns nothing when nothing applies.** That is deliberate: Rohan's agent treats every returned advisory as risk-increasing, so quiet days must return 0 notices.

## 3. Getting production up (Vercel + Render)

**Render (API):**
1. render.com → New → Blueprint → connect `flightsense_agents`.
2. It reads `render.yaml`: pip install, `rebuild_model.py` (≈5 min), uvicorn on `$PORT`.
3. Copy the URL, e.g. `https://flightsense-api.onrender.com`.
4. Verify: open `<url>/api/status` → expect `"flights_loaded": 92780` and five tools `CONNECTED`, `"errors": {}`.
5. Free tier sleeps after 15 min idle; first request after that takes ~1 min. Warm it up before a demo.

**Vercel (page):**
1. Project → Settings → General → **Root Directory = `app/frontend`**. (Root deploy 404s because the repo root has no site.)
2. Settings → Environment Variables → `VITE_API_URL` = the Render URL, no trailing slash.
3. Deployments → Redeploy.
4. Open the page; the status bar at the top should show `Flights: 92,780` and green pills for every tool. If it says "API not reachable", the env var is missing or Render is asleep.

CORS is handled: the API allows `*.vercel.app` plus anything in `FLIGHTSENSE_CORS`.

**Fallbacks:** run the API locally and set `VITE_API_URL` to an `ngrok http 8000` URL; or run everything locally (`app/README.md`).

## 4. Prompting the agents on the hosted page

The page has two tabs.

### "Ask the agents"

1. **Pick a flight.** Use a quick-pick chip, or search by From / To / Date / Airline and click a row. Only ATL, DFW, ORD, DEN, JFK and 2024 dates exist. Test-month flights (Oct–Dec) are the honest ones; Jan–Sep flights were in training.
2. **Choose a mode.** Fixed (works without Gemini). Dynamic and Single LLM need Gemini on the API.
3. **Ask.** Fixed mode returns in under a second. The result shows probability, risk level, actual outcome, key factors with the agent that supplied each one, a recommendation, and a collapsible "What each agent returned".

Scripted outcomes (slide numbers; the rebuilt model is 1–2 points lower):

| Flight | How to get it | Expect | Point at |
|---|---|---|---|
| UA1778 DFW→ORD Nov 3 12:29 | chip "Stormy" | ~25% moderate; arrived 63 min late | semantic_agent: 1 notice, severe_weather_thunderstorms, hail, strong wind, severity 1.0; graph: 1 active advisory at DFW |
| AA328 DFW→ORD Nov 12 08:35 | chip "Calm" | ~10% low; 13 min early | semantic_agent: 0 notices. American has worse route history (30%) yet lower risk: weather decides |
| F9 1441 ATL→ORD Nov 11 07:05 | chip "Fog" | ~16% low; 101 min late | semantic_agent: ATL LIFR advisory (ceilings < 500 ft, vis < 1 mi); flight history 61% late. Model missed it, explanation caught it |
| DL1139 ATL→ORD Dec 21 20:20 | search ATL→ORD, 2024-12-21, DL | ~22% moderate; 31 min late | 20:00 ATL departures 38.7% late; no advisories |
| B6 1297 JFK→DEN Nov 27 09:00 | search JFK→DEN, 2024-11-27, B6 | ~16% low; 20 min late | DEN snow, JetBlue 35% on route. Thanksgiving Wednesday, which the model can't see |
| UA1705 ORD→DFW Oct 14 08:51 | search ORD→DFW, 2024-10-14, UA | ~9% low; 4 min early | flight history 12% late; correct low call |
| DL356 JFK→DFW Dec 16 08:30 | search JFK→DFW, 2024-12-16, DL | ~13% low; 27 min early | correct low call despite JFK rain |

Dynamic-mode prompts (Gemini on; leave the flight unselected, it finds the flight from the words):

- "How likely is my United flight from Dallas to Chicago on Sunday November 3rd 2024 around 12:30 to be delayed, and why?"
- "Will American 328 from DFW to ORD on November 12, 2024 be on time?"
- "I'm on Frontier 1441 Atlanta to Chicago at 7:05am on November 11, 2024. Should I worry?"
- "Which is riskier: United DFW to ORD on Nov 3 or American DFW to ORD on Nov 12, 2024?"
- "Are there any FAA weather advisories affecting Denver arrivals on November 27, 2024?"

Single-LLM mode (Gemini on): pick a flight, keep the default question. Expect general-knowledge prose with no numbers; the Thanksgiving flight is the best contrast (plain LLM says high, agents say low).

### "Advisory search"

Hits `rag_tools.search_docs` + `classify_report` directly; works even if the flight table failed to load.

- `weather advisories affecting DFW around 2024-11-03; conditions: thunderstorm` → the Nov 3 severe thunderstorm advisory
- `fog low visibility Atlanta 2024-11-11` → the LIFR advisory behind the Frontier delay
- `snow Denver November` → DEN winter advisories
- `turbulence Chicago` → ORD turbulence advisories
- `advisories affecting LAX` → nothing, by design (not in the corpus)

### API directly (curl / Postman)

```
GET  <api>/api/status
GET  <api>/api/flights?origin=DFW&dest=ORD&date=2024-11-03&carrier=UA
POST <api>/api/ask      {"question": "...", "flight_id": "UA1778_2024-11-03_DFWORD_1229", "mode": "fixed"}
GET  <api>/api/advisories?q=thunderstorm%20DFW%202024-11-03&k=5
```

Flight ids look like `UA1778_2024-11-03_DFWORD_1229` (carrier+number, date, origin+dest, HHMM local departure).

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Vercel 404 "This page doesn't exist" | Root Directory not set | Set to `app/frontend`, redeploy |
| Page loads, "API not reachable" | `VITE_API_URL` missing, or Render asleep/absent | Set env var, redeploy; hit `/api/status` to wake Render |
| Status bar: Flights not loaded, error mentions pyarrow | pyarrow missing | in `requirements.txt`; reinstall |
| prediction_agent ERROR "model artifacts are missing" | no `delay_model.joblib` beside `model_tools.py` | run `rebuild_model.py` |
| prediction_agent ERROR "columns are missing: HIST_*_7D" | wrong joblib (`recent_history_*`) renamed to `delay_model.joblib` | delete it, run `rebuild_model.py` |
| `Can't get attribute '_RemainderColsList'` | scikit-learn ≠ 1.6.1 | `pip install scikit-learn==1.6.1` |
| Probability blank after fixing the model | API cached the failed load | restart the API |
| Dynamic / Single LLM: "needs Gemini" | `FLIGHTSENSE_LLM` not 1 or no Vertex access | see 2a |
| Colab "Run all" greyed out | shared notebook | Shift+Enter cell by cell, or File → Save a copy in Drive |
| Colab grading cell `KeyError: answer_id` | BOM in Stephen's CSV header | read with `encoding='utf-8-sig'` (already patched in the notebook) |

## 6. Open items

- [ ] Vercel: set Root Directory and `VITE_API_URL`; Render: create the Blueprint.
- [ ] Slide 12 in the team deck still says "Only 5 thunderstorm advisories"; correct text: "Few thunderstorm advisories (44 of 488, 12 at DFW): small samples". Fixed copy: `FlightSense AI (Matthew edits).pptx`.
- [ ] Slide 11 footnote says "two blind graders"; Matthew's half was Claude-assisted (professor allowed it). Reword if asked.
- [ ] Ask Stephen to re-upload the original `delay_model.joblib` to Drive so Rohan's Colab prediction agent works live.
- [ ] Optional: remove the stale `05_results/flightsense_agents.py` from the repo.
- [ ] Optional: Gemini on Render (service account + `FLIGHTSENSE_LLM=1`) to enable Dynamic and Single-LLM modes in production.

## 7. Session log (what was done today, in order)

1. Read the team deck; confirmed slides 8/12/13 match the data except the "5 thunderstorm advisories" claim (real: 44 of 488).
2. Graded the 40 blind answers → `agent_blind_scoring_matthew.csv`; team averages came out correctness 3.4 across setups, evidence 1.65 / 4.40 / 4.50 / 4.70.
3. Fixed slide 12 in a copy of the deck (count + "holiday peaks" next step + notes).
4. Wrote `FlightSense_handoff_for_ChatGPT.md`.
5. Debugged the Colab grading cell (BOM in Stephen's CSV).
6. Built the local tester (`app/`), got all six agents running locally; diagnosed the missing `delay_model.joblib` and wrote `rebuild_model.py`.
7. Pushed the repo; added Vercel/Render hosting support.
