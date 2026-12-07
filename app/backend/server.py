"""FlightSense local API: wraps Rohan's flightsense_agents.py for the React frontend.

Run from final_project/app/backend:
    python -m uvicorn server:app --reload --port 8000

Expected files (same layout as the shared Drive folder), relative to final_project/:
    02_data_clean/flights_2024_model_ready.parquet   flight table (required for agents)
    04_notebooks/flightsense_agents.py               newest agent module (falls back to 05_results/)
    05_results/rag_tools.py + cwa_2024_airport_advisories.csv   Matthew's semantic tools
    05_results/model_tools.py (+ its model files)    Stephen's predict_delay
    05_results/graph_tools.py + flight_graph.pkl     Valentina's graph_query

Gemini (optional): set FLIGHTSENSE_LLM=1 before starting, after
`pip install google-genai` and `gcloud auth application-default login`.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import traceback
from dataclasses import asdict, is_dataclass
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE = os.environ.get('FLIGHTSENSE_BASE') or os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
RESULTS = os.path.join(BASE, '05_results')
DATA_PATH = os.path.join(BASE, '02_data_clean', 'flights_2024_model_ready.parquet')
AGENT_CANDIDATES = [os.path.join(BASE, '04_notebooks', 'flightsense_agents.py'),
                    os.path.join(RESULTS, 'flightsense_agents.py')]

PROJECT_ID = os.environ.get('FLIGHTSENSE_PROJECT', 'flightsense-ai')
LOCATION = os.environ.get('FLIGHTSENSE_LOCATION', 'global')
MODEL_ID = os.environ.get('FLIGHTSENSE_MODEL', 'gemini-3.8-flash')
USE_LLM = os.environ.get('FLIGHTSENSE_LLM', '0') == '1'

STATE: dict[str, Any] = {'fs': None, 'data': None, 'toolbox': None, 'llm': None,
                         'rag': None, 'errors': {}}


def _load_module(name: str, path: str):
    if os.path.dirname(path) not in sys.path:
        sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses need the module registered while it executes
    spec.loader.exec_module(mod)
    return mod


def _clean(x: Any) -> Any:
    """Make agent output JSON-safe (numpy, pandas, NaN, dataclasses)."""
    if is_dataclass(x) and not isinstance(x, type):
        x = asdict(x)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_clean(v) for v in x]
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if hasattr(x, 'item'):  # numpy scalar
        try:
            return _clean(x.item())
        except Exception:
            pass
    if hasattr(x, 'isoformat'):
        return x.isoformat()
    return str(x)


def startup() -> None:
    errs = STATE['errors']
    # Matthew's semantic tools: work without the flight table
    rag_path = os.path.join(RESULTS, 'rag_tools.py')
    if os.path.exists(rag_path):
        try:
            STATE['rag'] = _load_module('rag_tools', rag_path)
        except Exception:
            errs['rag_tools.py'] = traceback.format_exc()
    # Rohan's agents
    agent_path = next((p for p in AGENT_CANDIDATES if os.path.exists(p)), None)
    if agent_path is None:
        errs['flightsense_agents.py'] = 'not found in 04_notebooks/ or 05_results/'
        return
    try:
        fs = _load_module('flightsense_agents', agent_path)
        STATE['fs'], STATE['agent_path'] = fs, agent_path
    except Exception:
        errs['flightsense_agents.py'] = traceback.format_exc()
        return
    try:
        STATE['toolbox'] = fs.connect_tools(RESULTS)
        errs.update(STATE['toolbox'].errors)
    except Exception:
        errs['connect_tools'] = traceback.format_exc()
    if os.path.exists(DATA_PATH):
        try:
            STATE['data'] = fs.FlightData.from_parquet(DATA_PATH)
        except Exception:
            errs['flight data'] = traceback.format_exc()
    else:
        errs['flight data'] = f'missing {DATA_PATH}'
    if USE_LLM:
        try:
            if hasattr(fs, 'PRICES_PER_1M_TOKENS'):
                fs.PRICES_PER_1M_TOKENS.update({'input': 0.75, 'output': 3.75})
            llm = fs.GeminiLLM(project=PROJECT_ID, location=LOCATION, model=MODEL_ID,
                               thinking_level='low')
            llm.ping()
            STATE['llm'] = llm
        except Exception:
            errs['gemini'] = traceback.format_exc()


app = FastAPI(title='FlightSense local API')
_origins = ['http://localhost:5173'] + [
    o.strip() for o in os.environ.get('FLIGHTSENSE_CORS', '').split(',') if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_origin_regex=r'https://.*\.vercel\.app',
                   allow_methods=['*'], allow_headers=['*'])
startup()


def _need_data():
    if STATE['data'] is None or STATE['fs'] is None:
        raise HTTPException(503, 'Flight data or agent module not loaded; see /api/status.')
    return STATE['fs'], STATE['data'], STATE['toolbox']


@app.get('/api/status')
def status():
    tb = STATE['toolbox']
    data = STATE['data']
    return _clean({
        'base': BASE,
        'agent_module': STATE.get('agent_path'),
        'flights_loaded': None if data is None else len(data.df),
        'tools': tb.status if tb else {},
        'semantic_tools_local': STATE['rag'] is not None,
        'gemini': STATE['llm'] is not None,
        'gemini_requested': USE_LLM,
        'errors': {k: v[-1500:] for k, v in STATE['errors'].items()},
    })


@app.get('/api/flights')
def flights(origin: str | None = None, dest: str | None = None, date: str | None = None,
            carrier: str | None = None, limit: int = 50):
    _, data, _ = _need_data()
    return _clean(data.find_flights(origin=origin or None, dest=dest or None,
                                    date=date or None, carrier=carrier or None, limit=limit))


class AskBody(BaseModel):
    question: str
    flight_id: str | None = None
    mode: str = 'fixed'          # fixed | dynamic | single
    use_graph: bool = True


@app.post('/api/ask')
def ask(body: AskBody):
    fs, data, toolbox = _need_data()
    llm = STATE['llm']
    q = body.question.strip() or 'Will this flight arrive 15 or more minutes late, and why?'
    try:
        if body.mode == 'fixed':
            if not body.flight_id:
                raise HTTPException(400, 'Fixed mode needs a flight.')
            run = fs.run_fixed(q, body.flight_id, data, toolbox, llm=llm, use_graph=body.use_graph)
        elif body.mode in ('dynamic', 'single'):
            if llm is None:
                raise HTTPException(400, 'This mode needs Gemini: restart the API with FLIGHTSENSE_LLM=1.')
            if body.mode == 'single':
                if not body.flight_id:
                    raise HTTPException(400, 'Single-LLM mode needs a flight.')
                run = fs.run_single_llm(q, body.flight_id, data, llm)
            else:
                run = fs.run_dynamic(q, data, toolbox, llm, flight_id=body.flight_id or None)
        else:
            raise HTTPException(400, f'Unknown mode {body.mode!r}')
    except HTTPException:
        raise
    except KeyError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f'{type(e).__name__}: {e}')
    out = run.to_dict() if hasattr(run, 'to_dict') else run
    out = _clean(out)
    if run.flight_id:
        try:
            out['flight'] = _clean(data.get_flight(run.flight_id))
        except KeyError:
            pass
    return out


@app.get('/api/advisories')
def advisories(q: str, k: int = 5):
    rag = STATE['rag']
    if rag is None:
        raise HTTPException(503, 'rag_tools.py not loaded.')
    docs = rag.search_docs(q, k=k)
    return _clean([{**d, 'classification': rag.classify_report(d['text'])} for d in docs])
