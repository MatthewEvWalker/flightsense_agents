"""FlightSense AI: agents and orchestrator (owner: Rohan).

What lives here
---------------
* ``FlightData``: loads Valentina's model-ready parquet, looks flights up by a
  readable ``flight_id`` and keeps answer-leaking columns away from the agents.
* Five specialist agents. Each returns a ``ToolResult``
  (tool, status, records, notes, summary):
    - ``historical_agent``  past delay rates (training months only)
    - ``weather_agent``     origin/destination weather and its delay history
    - ``congestion_agent``  how busy the scheduled hour is at each airport
    - ``semantic_agent``    aviation notices (Matthew's search_docs / classify_report)
    - ``prediction_agent``  delay probability (Stephen's predict_delay)
  plus ``graph_agent`` for Valentina's graph_query.
* Teammate tools are plugged in with ``connect_tools``; until they land,
  clearly labelled placeholders keep everything runnable.
* Orchestrators: ``run_fixed`` (every agent, then one LLM write-up),
  ``run_dynamic`` (Gemini chooses tools with function calling) and
  ``run_single_llm`` (baseline with no agents).
* ``GeminiLLM`` talks to Vertex AI; ``results_table`` summarises runs.

Nothing in this file needs Colab; the notebook 04_agents_demo.ipynb wires it up.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Data contract (from 04_notebooks/01_data_pipeline)
# ---------------------------------------------------------------------------

#: Known only after the flight. Never shown to a model or the LLM before it predicts.
LEAKAGE_COLUMNS: list[str] = [
    'DEP_TIME', 'DEP_DELAY', 'DEP_DEL15', 'DEP_DELAY_GROUP', 'ARR_TIME', 'ARR_DELAY',
    'CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY',
    'LATE_AIRCRAFT_DELAY', 'DELAYED', 'CANCELLED', 'DIVERTED',
]

WEATHER_VARS = ['temperature_2m', 'precipitation', 'snowfall', 'cloud_cover',
                'wind_speed_10m', 'wind_gusts_10m', 'weather_code']

#: Inputs Valentina marked as safe for the prediction model.
SAFE_FEATURES: list[str] = (
    ['MONTH', 'DAY_OF_WEEK', 'DEP_HOUR', 'DISTANCE', 'OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST']
    + ['HIST_ROUTE_DELAY_RATE', 'HIST_AIRLINE_DELAY_RATE', 'HIST_ORIGIN_HOUR_DELAY_RATE']
    + [f'ORIGIN_W_{v}' for v in WEATHER_VARS]
    + [f'DEST_W_{v}' for v in WEATHER_VARS]
    + ['ORIGIN_SCHED_DEPS', 'DEST_SCHED_ARRS']
)

CARRIER_NAMES = {
    'AA': 'American Airlines', 'DL': 'Delta Air Lines', 'UA': 'United Airlines',
    'F9': 'Frontier Airlines', 'WN': 'Southwest Airlines', 'B6': 'JetBlue Airways',
    'NK': 'Spirit Airlines', 'OO': 'SkyWest Airlines', 'YX': 'Republic Airways',
    'MQ': 'Envoy Air', '9E': 'Endeavor Air',
}
AIRPORT_NAMES = {
    'ATL': 'Atlanta Hartsfield-Jackson', 'DFW': 'Dallas/Fort Worth',
    'ORD': "Chicago O'Hare", 'DEN': 'Denver', 'JFK': 'New York JFK',
}
DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Open-Meteo weather_code (WMO) descriptions.
WMO_CODES = {
    0: 'Clear sky', 1: 'Mainly clear', 2: 'Partly cloudy', 3: 'Overcast',
    45: 'Fog', 48: 'Freezing fog', 51: 'Light drizzle', 53: 'Moderate drizzle',
    55: 'Dense drizzle', 56: 'Light freezing drizzle', 57: 'Dense freezing drizzle',
    61: 'Slight rain', 63: 'Moderate rain', 65: 'Heavy rain',
    66: 'Light freezing rain', 67: 'Heavy freezing rain',
    71: 'Slight snow', 73: 'Moderate snow', 75: 'Heavy snow', 77: 'Snow grains',
    80: 'Slight rain showers', 81: 'Moderate rain showers', 82: 'Violent rain showers',
    85: 'Slight snow showers', 86: 'Heavy snow showers',
    95: 'Thunderstorm', 96: 'Thunderstorm with slight hail', 99: 'Thunderstorm with heavy hail',
}

#: Thresholds for weather flags. Tunable; documented on the slides.
WEATHER_THRESHOLDS = {
    'rain_mm': 0.5,          # precipitation per hour that counts as rain
    'heavy_rain_mm': 4.0,
    'strong_gusts_kmh': 40.0,
    'high_wind_kmh': 30.0,   # sustained wind
}

#: Delay-probability cut-offs for the low / moderate / high label (agreed Sun 12/6).
#: The test-month (Oct-Dec) delay rate is 17.6%, and "high" starts at the model's
#: own 0.3 cut-off for calling a flight delayed.
RISK_THRESHOLDS = {'moderate': 0.20, 'high': 0.30}

#: Probability at or above which a flight counts as "predicted delayed" in the
#: evaluation table: Stephen's tuned cut-off for the random forest.
DELAY_THRESHOLD = 0.3


def risk_category(prob: float | None) -> str | None:
    if prob is None:
        return None
    if prob >= RISK_THRESHOLDS['high']:
        return 'high'
    if prob >= RISK_THRESHOLDS['moderate']:
        return 'moderate'
    return 'low'


def _py(value: Any) -> Any:
    """Make numpy/pandas scalars JSON-safe (NaN -> None)."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _pct(rate: float | None) -> str:
    return 'n/a' if rate is None else f'{rate:.0%}'


def ordinal(n: int | None) -> str:
    if n is None:
        return 'n/a'
    suffix = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f'{n}{suffix}'


# ---------------------------------------------------------------------------
# Shared tool result format (same keys as Stephen's ToolResult, plus summary)
# ---------------------------------------------------------------------------

STATUS_OK = 'OK'
STATUS_PLACEHOLDER = 'PLACEHOLDER'      # stand-in until a teammate's function lands
STATUS_NOT_CONNECTED = 'NOT_CONNECTED'  # no stand-in possible; returns nothing
STATUS_ERROR = 'ERROR'


@dataclass
class ToolResult:
    tool: str
    status: str
    records: list[dict] = field(default_factory=list)
    notes: str = ''
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, max_records: int = 10) -> str:
        d = self.to_dict()
        d['records'] = d['records'][:max_records]
        return json.dumps(d, default=_py)


# ---------------------------------------------------------------------------
# Flight data access
# ---------------------------------------------------------------------------

def make_flight_id(carrier: str, flight_num: Any, date: Any, origin: str, dest: str,
                   crs_dep_time: Any) -> str:
    """Readable unique id, e.g. ``DL1234_2024-11-04_ATLJFK_1800``."""
    return (f'{carrier}{int(flight_num)}_{pd.Timestamp(date):%Y-%m-%d}_'
            f'{origin}{dest}_{int(crs_dep_time):04d}')


def _weather_flags(precip, snow, gusts, wind, code) -> list[str]:
    t = WEATHER_THRESHOLDS
    flags = []
    code = None if code is None or (isinstance(code, float) and math.isnan(code)) else int(code)
    if snow is not None and snow > 0:
        flags.append('snow')
    elif precip is not None and precip >= t['heavy_rain_mm']:
        flags.append('heavy_rain')
    elif precip is not None and precip >= t['rain_mm']:
        flags.append('rain')
    if gusts is not None and gusts >= t['strong_gusts_kmh']:
        flags.append('strong_gusts')
    if wind is not None and wind >= t['high_wind_kmh']:
        flags.append('high_wind')
    if code is not None and code >= 95:
        flags.append('thunderstorm')
    if code in (45, 48):
        flags.append('fog')
    if code in (56, 57, 66, 67):
        flags.append('freezing_precip')
    return flags


def _weather_flags_frame(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Vectorised version of _weather_flags for a whole table."""
    t = WEATHER_THRESHOLDS
    p, s = df[f'{prefix}precipitation'], df[f'{prefix}snowfall']
    g, w = df[f'{prefix}wind_gusts_10m'], df[f'{prefix}wind_speed_10m']
    c = df[f'{prefix}weather_code']
    snow = s > 0
    return pd.DataFrame({
        'snow': snow,
        'heavy_rain': ~snow & (p >= t['heavy_rain_mm']),
        'rain': ~snow & (p >= t['rain_mm']) & (p < t['heavy_rain_mm']),
        'strong_gusts': g >= t['strong_gusts_kmh'],
        'high_wind': w >= t['high_wind_kmh'],
        'thunderstorm': c >= 95,
        'fog': c.isin([45, 48]),
        'freezing_precip': c.isin([56, 57, 66, 67]),
    }, index=df.index)


class FlightData:
    """Valentina's model-ready table with leakage-safe accessors.

    Statistics the agents compute come from the training months only
    (``SPLIT == 'train'``), so a demo flight from Oct-Dec never sees its own outcome.
    """

    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df['FLIGHT_ID'] = [
            make_flight_id(c, n, d, o, t, dep) for c, n, d, o, t, dep in zip(
                df['OP_UNIQUE_CARRIER'], df['OP_CARRIER_FL_NUM'], df['FL_DATE'],
                df['ORIGIN'], df['DEST'], df['CRS_DEP_TIME'])
        ]
        dupes = df['FLIGHT_ID'].duplicated()
        self.dropped_duplicates = int(dupes.sum())
        if dupes.any():
            df = df[~dupes]
        self.df = df.set_index('FLIGHT_ID', drop=False)
        self.train = self.df[self.df['SPLIT'] == 'train']
        self.baseline_rate = float(self.train['DELAYED'].mean())
        self._train_origin_flags = _weather_flags_frame(self.train, 'ORIGIN_W_')
        self._train_dest_flags = _weather_flags_frame(self.train, 'DEST_W_')

    @classmethod
    def from_parquet(cls, path: str) -> 'FlightData':
        return cls(pd.read_parquet(path))

    # -- lookups ------------------------------------------------------------
    def _row(self, flight_id: str) -> pd.Series:
        try:
            return self.df.loc[flight_id]
        except KeyError:
            raise KeyError(f'Unknown flight_id {flight_id!r}. Use find_flights() to get a valid id.') from None

    def _public(self, row: pd.Series) -> dict:
        return {
            'flight_id': row['FLIGHT_ID'],
            'carrier': row['OP_UNIQUE_CARRIER'],
            'carrier_name': CARRIER_NAMES.get(row['OP_UNIQUE_CARRIER'], row['OP_UNIQUE_CARRIER']),
            'flight_num': int(row['OP_CARRIER_FL_NUM']),
            'origin': row['ORIGIN'],
            'dest': row['DEST'],
            'date': f"{pd.Timestamp(row['FL_DATE']):%Y-%m-%d}",
            'day_of_week': DAY_NAMES[int(row['DAY_OF_WEEK'])],
            'sched_dep': f"{pd.Timestamp(row['SCHED_DEP']):%H:%M}",
            'sched_arr': f"{pd.Timestamp(row['SCHED_ARR']):%H:%M}",
            'distance_miles': _py(row['DISTANCE']),
            'split': row['SPLIT'],
        }

    def get_flight(self, flight_id: str) -> dict:
        return self._public(self._row(flight_id))

    def llm_flight(self, flight_id: str) -> dict:
        """Flight details as shown to the LLM (no split label)."""
        return {k: v for k, v in self.get_flight(flight_id).items() if k != 'split'}

    def find_flights(self, origin: str | None = None, dest: str | None = None,
                     carrier: str | None = None, flight_num: int | None = None,
                     date: str | None = None, month: int | None = None,
                     dep_hour_min: int | None = None, dep_hour_max: int | None = None,
                     split: str | None = None, limit: int = 20) -> list[dict]:
        """Search schedule fields only. Returns public flight info, never outcomes."""
        d = self.df
        if origin:
            d = d[d['ORIGIN'] == origin.upper()]
        if dest:
            d = d[d['DEST'] == dest.upper()]
        if carrier:
            d = d[d['OP_UNIQUE_CARRIER'] == carrier.upper()]
        if flight_num is not None:
            d = d[d['OP_CARRIER_FL_NUM'] == float(flight_num)]
        if date:
            d = d[d['FL_DATE'] == pd.Timestamp(date)]
        if month is not None:
            d = d[d['MONTH'] == int(month)]
        if dep_hour_min is not None:
            d = d[d['DEP_HOUR'] >= int(dep_hour_min)]
        if dep_hour_max is not None:
            d = d[d['DEP_HOUR'] <= int(dep_hour_max)]
        if split:
            d = d[d['SPLIT'] == split]
        d = d.sort_values('SCHED_DEP').head(int(limit))
        return [self._public(r) for _, r in d.iterrows()]

    def model_features(self, flight_id: str) -> dict:
        """The exact inputs predict_delay may use (no leakage columns)."""
        row = self._row(flight_id)
        return {c: _py(row[c]) for c in SAFE_FEATURES}

    def actual_outcome(self, flight_id: str) -> dict:
        """What really happened. Only for showing next to a prediction afterwards."""
        row = self._row(flight_id)
        return {'delayed': bool(row['DELAYED']), 'arr_delay_min': _py(row['ARR_DELAY'])}


# ---------------------------------------------------------------------------
# Agents 1-3: read straight from the data file
# ---------------------------------------------------------------------------

def _rate(frame: pd.DataFrame) -> tuple[float | None, int]:
    n = int(len(frame))
    return (float(frame['DELAYED'].mean()) if n else None), n


def historical_agent(data: FlightData, flight_id: str) -> ToolResult:
    """Past delay rates for this flight number, airline-on-route, route, airline
    and departure hour, from training months only."""
    row = data._row(flight_id)
    tr = data.train
    c, o, d, h = row['OP_UNIQUE_CARRIER'], row['ORIGIN'], row['DEST'], row['DEP_HOUR']
    fl = row['OP_CARRIER_FL_NUM']
    groups = [
        ('same_flight_number', f'{c}{int(fl)} on {o}-{d}',
         tr[(tr['OP_UNIQUE_CARRIER'] == c) & (tr['OP_CARRIER_FL_NUM'] == fl)
            & (tr['ORIGIN'] == o) & (tr['DEST'] == d)]),
        ('airline_on_route', f'{c} flights {o}-{d}',
         tr[(tr['OP_UNIQUE_CARRIER'] == c) & (tr['ORIGIN'] == o) & (tr['DEST'] == d)]),
        ('route', f'all airlines {o}-{d}', tr[(tr['ORIGIN'] == o) & (tr['DEST'] == d)]),
        ('airline', f'{c} across the 5 airports', tr[tr['OP_UNIQUE_CARRIER'] == c]),
        ('origin_hour', f'departures from {o} at {int(h):02d}:00',
         tr[(tr['ORIGIN'] == o) & (tr['DEP_HOUR'] == h)]),
    ]
    records = []
    for metric, desc, frame in groups:
        rate, n = _rate(frame)
        records.append({'metric': metric, 'description': desc, 'rate': rate, 'n': n})
    records.append({'metric': 'overall_baseline', 'description': 'all training flights',
                    'rate': data.baseline_rate, 'n': int(len(tr))})

    best = next((r for r in records if r['n'] >= 10), records[2])
    diff = (best['rate'] or 0) - data.baseline_rate
    signal = 'above_baseline' if diff > 0.05 else 'below_baseline' if diff < -0.05 else 'near_baseline'
    notes = (f"{best['description']}: late {_pct(best['rate'])} of the time in Jan-Sep "
             f"(n={best['n']}) vs overall baseline {_pct(data.baseline_rate)}.")
    return ToolResult('historical_agent', STATUS_OK, records, notes,
                      {'history_signal': signal, 'headline_rate': best['rate'],
                       'headline_metric': best['metric']})


def weather_agent(data: FlightData, flight_id: str) -> ToolResult:
    """Weather at the origin (departure hour) and destination (arrival hour),
    risk flags, and how often similar conditions caused delays in Jan-Sep.

    Weather is observed reanalysis used as a stand-in for a forecast."""
    row = data._row(flight_id)
    records = []
    for role, prefix, airport_col, flags_frame, time_col in [
        ('origin', 'ORIGIN_W_', 'ORIGIN', data._train_origin_flags, 'SCHED_DEP'),
        ('destination', 'DEST_W_', 'DEST', data._train_dest_flags, 'SCHED_ARR'),
    ]:
        v = {k: _py(row[f'{prefix}{k}']) for k in WEATHER_VARS}
        flags = _weather_flags(v['precipitation'], v['snowfall'], v['wind_gusts_10m'],
                               v['wind_speed_10m'], v['weather_code'])
        at_airport = data.train[airport_col] == row[airport_col]
        if flags:
            similar = at_airport & flags_frame[flags].any(axis=1)
        else:
            similar = at_airport & ~flags_frame.any(axis=1)
        rate, n = _rate(data.train[similar])
        code = v['weather_code']
        records.append({
            'airport_role': role,
            'airport': row[airport_col],
            'local_time': f'{pd.Timestamp(row[time_col]):%Y-%m-%d %H:00}',
            'conditions': WMO_CODES.get(int(code), f'code {code}') if code is not None else 'unknown',
            'temperature_c': v['temperature_2m'],
            'precipitation_mm': v['precipitation'],
            'snowfall_cm': v['snowfall'],
            'wind_kmh': v['wind_speed_10m'],
            'gusts_kmh': v['wind_gusts_10m'],
            'cloud_cover_pct': v['cloud_cover'],
            'flags': flags,
            'similar_conditions_delay_rate': rate,
            'similar_conditions_n': n,
        })

    all_flags = records[0]['flags'] + records[1]['flags']
    severe = {'heavy_rain', 'snow', 'thunderstorm', 'freezing_precip'}
    if len(all_flags) >= 2 or severe & set(all_flags):
        risk = 'high'
    elif all_flags:
        risk = 'moderate'
    else:
        risk = 'low'
    parts = []
    for r in records:
        desc = ', '.join(r['flags']) if r['flags'] else 'no weather flags'
        parts.append(f"{r['airport']} ({r['airport_role']}): {r['conditions']}, {desc}; "
                     f"similar conditions delayed {_pct(r['similar_conditions_delay_rate'])} "
                     f"(n={r['similar_conditions_n']})")
    return ToolResult('weather_agent', STATUS_OK, records, '. '.join(parts) + '.',
                      {'weather_risk': risk, 'flags': all_flags})


def congestion_agent(data: FlightData, flight_id: str) -> ToolResult:
    """How busy the scheduled hour is at each airport compared with that
    airport's usual traffic, and the Jan-Sep delay rate at that busy level.
    Counts are domestic only, so JFK is understated."""
    row = data._row(flight_id)
    tr = data.train
    records = []
    for role, airport_col, count_col in [('origin', 'ORIGIN', 'ORIGIN_SCHED_DEPS'),
                                         ('destination', 'DEST', 'DEST_SCHED_ARRS')]:
        airport = row[airport_col]
        value = int(row[count_col])
        dist = tr.loc[tr[airport_col] == airport, count_col]
        if len(dist):
            pct = int(round((dist <= value).mean() * 100))
            q33, q75 = dist.quantile(0.33), dist.quantile(0.75)
        else:
            pct, q33, q75 = None, None, None
        if pct is None:
            level, band = 'unknown', tr.iloc[0:0]
        elif pct >= 75:
            level, band = 'busy', tr[(tr[airport_col] == airport) & (tr[count_col] >= q75)]
        elif pct <= 33:
            level, band = 'quiet', tr[(tr[airport_col] == airport) & (tr[count_col] <= q33)]
        else:
            level, band = 'normal', tr[(tr[airport_col] == airport) & (tr[count_col] > q33)
                                       & (tr[count_col] < q75)]
        rate, n = _rate(band)
        records.append({
            'airport_role': role, 'airport': airport,
            'scheduled_flights_that_hour': value,
            'airport_typical_hour': _py(dist.median()) if len(dist) else None,
            'percentile_vs_airport': pct, 'busy_level': level,
            'same_busy_level_delay_rate': rate, 'same_busy_level_n': n,
        })
    notes = '; '.join(
        f"{r['airport']} {r['airport_role']}: {r['scheduled_flights_that_hour']} scheduled "
        f"flights that hour ({r['busy_level']}, {ordinal(r['percentile_vs_airport'])} percentile), "
        f"delay rate at that level {_pct(r['same_busy_level_delay_rate'])}"
        for r in records)
    if 'JFK' in (row['ORIGIN'], row['DEST']):
        notes += '. Note: counts are domestic flights only, so JFK traffic is understated'
    busy = [r['busy_level'] for r in records]
    level = 'high' if 'busy' in busy else 'low' if set(busy) <= {'quiet'} else 'moderate'
    return ToolResult('congestion_agent', STATUS_OK, records, notes + '.',
                      {'congestion_risk': level})


# ---------------------------------------------------------------------------
# Teammate tools: contract, placeholders and plug-in
# ---------------------------------------------------------------------------
#
# PROPOSED CONTRACT (to confirm with the team):
#   predict_delay(features: dict) -> {"prob_delay": float, "model": str,
#                                     "top_factors": [{"feature": str, "effect": str}]}
#       features = FlightData.model_features(...) i.e. exactly SAFE_FEATURES.
#       A bare float is also accepted.
#   search_docs(query: str, k: int = 5) -> [{"doc_id", "title", "source", "date",
#                                            "text", "score"}]
#   classify_report(text: str) -> {"category": str, "airports": [str],
#                                  "time_period": str, "confidence": float}
#   graph_query(question: str, flight: dict | None = None) -> [dict, ...]
#       each record ideally has "path" (the multi-hop chain) and "source".
# Each teammate saves a .py file in 05_results with the function(s):
#   model_tools.py (Stephen), rag_tools.py (Matthew), graph_tools.py (Valentina).
# Returning a ToolResult-style dict {"tool","status","records","notes"} also works.

TEAMMATE_TOOLS = {
    'predict_delay': {'file': 'model_tools.py', 'owner': 'Stephen', 'due': 'Sat 2pm'},
    'search_docs': {'file': 'rag_tools.py', 'owner': 'Matthew', 'due': 'Sat 2pm'},
    'classify_report': {'file': 'rag_tools.py', 'owner': 'Matthew', 'due': 'Sat 2pm'},
    'graph_query': {'file': 'graph_tools.py', 'owner': 'Valentina', 'due': 'Sat 6pm'},
    # Optional extra from Matthew: advisories in force at the flight's own times.
    'advisories_for_flight': {'file': 'rag_tools.py', 'owner': 'Matthew', 'due': 'optional'},
}

#: Time zones of the five airports, to compare local schedules with UTC advisory times.
AIRPORT_TZ = {'ATL': 'America/New_York', 'JFK': 'America/New_York', 'DFW': 'America/Chicago',
              'ORD': 'America/Chicago', 'DEN': 'America/Denver'}


def placeholder_predict_delay(features: dict) -> dict:
    """Stand-in until Stephen's model lands: the average of the three
    historical delay rates. Good enough to wire the pipeline, not a model."""
    rates = [features.get(k) for k in
             ('HIST_ROUTE_DELAY_RATE', 'HIST_AIRLINE_DELAY_RATE', 'HIST_ORIGIN_HOUR_DELAY_RATE')]
    rates = [r for r in rates if r is not None]
    prob = float(sum(rates) / len(rates)) if rates else 0.243
    return {'prob_delay': prob, 'model': 'placeholder (mean of historical rates)',
            'top_factors': []}


class Toolbox:
    """The teammate functions the agents can call, with their connection status."""

    def __init__(self):
        self.functions: dict[str, Callable] = {}
        self.errors: dict[str, str] = {}          # file name -> traceback text
        self._error_status: dict[str, str] = {}   # tool name -> 'ERROR: ...'

    def register(self, name: str, fn: Callable) -> None:
        if name not in TEAMMATE_TOOLS:
            raise ValueError(f'Unknown tool {name!r}; expected one of {list(TEAMMATE_TOOLS)}')
        self.functions[name] = fn
        self._error_status.pop(name, None)

    def get(self, name: str) -> Callable | None:
        return self.functions.get(name)

    @property
    def status(self) -> dict[str, str]:
        out = {}
        for name in TEAMMATE_TOOLS:
            if name in self.functions:
                out[name] = 'CONNECTED'
            elif name in self._error_status:
                out[name] = self._error_status[name]
            elif name == 'predict_delay':
                out[name] = STATUS_PLACEHOLDER
            else:
                out[name] = STATUS_NOT_CONNECTED
        return out

    def status_table(self) -> pd.DataFrame:
        return pd.DataFrame([{'tool': n, 'owner': m['owner'], 'file': m['file'],
                              'due': m['due'], 'status': self.status[n]}
                             for n, m in TEAMMATE_TOOLS.items()])


def connect_tools(results_dir: str) -> Toolbox:
    """Load teammates' functions from .py files in ``results_dir`` (05_results).
    Missing files keep their placeholder; broken files are reported, not raised."""
    tb = Toolbox()
    by_file: dict[str, list[str]] = {}
    for name, meta in TEAMMATE_TOOLS.items():
        by_file.setdefault(meta['file'], []).append(name)
    for file_name, tool_names in by_file.items():
        path = os.path.join(results_dir, file_name)
        if not os.path.exists(path):
            continue
        mod_name = f'flightsense_teammate_{file_name[:-3]}'
        try:
            if results_dir not in sys.path:
                sys.path.insert(0, results_dir)  # let their module import its own helpers
            spec = importlib.util.spec_from_file_location(mod_name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as e:  # report and keep going
            tb.errors[file_name] = traceback.format_exc()
            for n in tool_names:
                tb._error_status[n] = f'ERROR: {type(e).__name__}: {e}'
            continue
        for n in tool_names:
            fn = getattr(module, n, None)
            if callable(fn):
                tb.register(n, fn)
            elif TEAMMATE_TOOLS[n]['due'] != 'optional':
                tb._error_status[n] = f'ERROR: {file_name} has no function {n}()'
    return tb


def _records_from(out: Any) -> list[dict]:
    """Accept a list, a dict, a ToolResult or a ToolResult-style dict."""
    if out is None:
        return []
    if isinstance(out, ToolResult):
        return list(out.records)
    if isinstance(out, pd.DataFrame):
        return out.to_dict('records')
    if isinstance(out, dict):
        if isinstance(out.get('records'), list):
            return list(out['records'])
        return [out]
    if isinstance(out, (list, tuple)):
        return [r if isinstance(r, dict) else {'value': r} for r in out]
    return [{'value': out}]


def _call(fn: Callable, *args, **kwargs) -> tuple[Any, str | None]:
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, f'{type(e).__name__}: {e}'


# ---------------------------------------------------------------------------
# Agents 4-6: call teammate tools
# ---------------------------------------------------------------------------

def prediction_agent(data: FlightData, flight_id: str, toolbox: Toolbox) -> ToolResult:
    """Delay probability from Stephen's model, using only SAFE_FEATURES."""
    features = data.model_features(flight_id)
    fn = toolbox.get('predict_delay')
    status = STATUS_OK if fn else STATUS_PLACEHOLDER
    out, err = _call(fn or placeholder_predict_delay, features)
    if err:
        return ToolResult('prediction_agent', STATUS_ERROR, [], f'predict_delay failed: {err}')
    if isinstance(out, (int, float, np.floating)):
        rec = {'prob_delay': float(out)}
    else:
        recs = _records_from(out)
        rec = dict(recs[0]) if recs else {}
    prob = rec.get('prob_delay', rec.get('probability', rec.get('prob')))
    if prob is None or not (0 <= float(prob) <= 1):
        return ToolResult('prediction_agent', STATUS_ERROR, [rec],
                          f'predict_delay returned no probability in [0, 1]: {rec}')
    prob = float(prob)
    rec['prob_delay'] = prob
    rec['risk'] = risk_category(prob)
    model = rec.get('model', 'unknown model')
    notes = f'{model}: {_pct(prob)} chance of arriving 15+ min late ({rec["risk"]} risk).'
    if status == STATUS_PLACEHOLDER:
        notes = 'PLACEHOLDER until Stephen\'s predict_delay is connected. ' + notes
    return ToolResult('prediction_agent', status, [rec], notes,
                      {'prob_delay': prob, 'risk': rec['risk'], 'model': model})


def _default_doc_query(flight: dict, flags: list[str]) -> str:
    q = (f"Flight delays, ground stops, traffic management or weather advisories affecting "
         f"{flight['origin']} ({AIRPORT_NAMES.get(flight['origin'], '')}) or "
         f"{flight['dest']} ({AIRPORT_NAMES.get(flight['dest'], '')}) around {flight['date']}")
    if flags:
        q += f"; conditions: {', '.join(sorted(set(flags)))}"
    return q


def _sched_local_times(row: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Scheduled departure and arrival as local timestamps; an arrival clock time
    earlier than the departure's means the flight lands the next day."""
    dep, arr = pd.Timestamp(row['SCHED_DEP']), pd.Timestamp(row['SCHED_ARR'])
    arr = dep.normalize() + (arr - arr.normalize())
    if arr < dep:
        arr += pd.Timedelta(days=1)
    return dep, arr


def _departure_utc(row: pd.Series) -> pd.Timestamp | None:
    tz = AIRPORT_TZ.get(row['ORIGIN'])
    if tz is None:
        return None
    dep = _sched_local_times(row)[0]
    t = pd.Series([dep]).dt.tz_localize(tz, ambiguous='NaT', nonexistent='shift_forward').iloc[0]
    return None if pd.isna(t) else t.tz_convert('UTC')


def _issued_after(doc: dict, dep_utc: pd.Timestamp | None) -> bool:
    """True only when the doc carries an issue time that is after departure.
    Matthew's records use ``issue_utc``; Valentina's graph uses ``issued_utc``."""
    raw = doc.get('issue_utc') or doc.get('issued_utc')
    if dep_utc is None or raw in (None, ''):
        return False
    try:
        issued = pd.Timestamp(raw)
    except (ValueError, TypeError):
        return False
    issued = issued.tz_localize('UTC') if issued.tzinfo is None else issued.tz_convert('UTC')
    return issued > dep_utc


def semantic_agent(data: FlightData, flight_id: str, toolbox: Toolbox,
                   query: str | None = None, k: int = 5, classify_top: int = 3) -> ToolResult:
    """Finds FAA notices relevant to the flight and labels the disruption type of
    the top few (Matthew's classify_report).

    Without a query it uses Matthew's advisories_for_flight (advisories in force
    at the flight's scheduled departure/arrival), falling back to search_docs.
    With a query (dynamic orchestration) it uses search_docs. Either way only
    notices issued before the scheduled departure are kept: a pre-flight
    prediction must not see the future."""
    flight = data.get_flight(flight_id)
    row = data._row(flight_id)
    advisories = toolbox.get('advisories_for_flight')
    search = toolbox.get('search_docs')
    if not (search or (advisories and not query)):
        return ToolResult('semantic_agent', STATUS_NOT_CONNECTED, [],
                          "Document search not connected yet (Matthew's search_docs, due Sat 2pm).")

    docs, dropped, tool_notes, source_tool, err = None, 0, '', None, None
    if advisories and not query:
        dep, arr = _sched_local_times(row)
        out, err = _call(advisories, flight['origin'], flight['dest'],
                         dep_time=f'{dep:%Y-%m-%d %H:%M}', arr_time=f'{arr:%Y-%m-%d %H:%M}',
                         times_are='local', window_hours=2.0, k=50)
        if not err and isinstance(out, dict) and out.get('status') == 'error':
            err = out.get('notes', 'advisories_for_flight returned an error')
        if err:
            err = f'advisories_for_flight failed: {err}'
        else:
            found = _records_from(out)
            docs = [d for d in found if d.get('issued_before_departure') is not False]
            dropped = len(found) - len(docs)
            tool_notes = out.get('notes', '') if isinstance(out, dict) else ''
            source_tool = 'advisories_for_flight'
    if docs is None and search:
        flags = (_weather_flags(row['ORIGIN_W_precipitation'], row['ORIGIN_W_snowfall'],
                                row['ORIGIN_W_wind_gusts_10m'], row['ORIGIN_W_wind_speed_10m'],
                                row['ORIGIN_W_weather_code'])
                 + _weather_flags(row['DEST_W_precipitation'], row['DEST_W_snowfall'],
                                  row['DEST_W_wind_gusts_10m'], row['DEST_W_wind_speed_10m'],
                                  row['DEST_W_weather_code']))
        query = query or _default_doc_query(flight, flags)
        out, serr = _call(search, query, k=k)
        if serr:
            return ToolResult('semantic_agent', STATUS_ERROR, [], f'search_docs failed: {serr}')
        found = _records_from(out)
        dep_utc = _departure_utc(row)
        docs = [d for d in found if not _issued_after(d, dep_utc)]
        dropped, source_tool, err = len(found) - len(docs), 'search_docs', None
    if docs is None:
        return ToolResult('semantic_agent', STATUS_ERROR, [], err or 'no document tool available')

    docs = docs[:k]
    classify = toolbox.get('classify_report')
    records = []
    for i, doc in enumerate(docs):
        # search_docs uses doc_id/title/text/date; advisories_for_flight uses
        # product_id/plain_text/narrative/issue_local.
        text = str(doc.get('text') or doc.get('plain_text') or doc.get('narrative') or '')
        title = doc.get('title') or (
            f"{doc.get('airport', '')} advisory: {', '.join(doc.get('hazards') or []) or 'weather'}"
            + (f" ({doc['issue_local']})" if doc.get('issue_local') else '')).strip()
        rec = {'doc_id': doc.get('doc_id') or doc.get('product_id'), 'title': title,
               'source': doc.get('source'),
               'date': doc.get('date') or (str(doc.get('issue_local') or '')[:10] or None),
               'score': doc.get('score'), 'text': text[:600],
               'category': None, 'airports': None, 'time_period': None}
        doc = {**doc, 'text': text}
        for extra in ('airport', 'leg', 'active_at_time', 'minutes_from_time', 'hazards',
                      'severity', 'issue_utc', 'expire_utc'):
            if extra in doc:
                rec[extra] = doc[extra]
        if classify and i < classify_top:
            label, cerr = _call(classify, doc.get('text', ''))
            if cerr:
                rec['classify_error'] = cerr
            else:
                if not isinstance(label, dict):
                    recs = _records_from(label)
                    label = recs[0] if recs else {}
                rec.update({k2: label.get(k2) for k2 in ('category', 'airports', 'time_period',
                                                         'confidence')})
        records.append(rec)
    cats = sorted({r['category'] for r in records if r.get('category')})
    if records:
        notes = (f'{len(records)} relevant notice(s) issued before departure'
                 + (f"; disruption types: {', '.join(cats)}" if cats else '')
                 + ('' if classify else ' (classify_report not connected)') + '.')
    else:
        notes = 'No FAA notices issued before departure apply to this flight.'
    if dropped:
        notes += (f' Left out {dropped} notice(s) issued after departure '
                  '(not known before the flight).')
    if tool_notes:
        notes += f' [{source_tool}] {tool_notes}'
    return ToolResult('semantic_agent', STATUS_OK, records, notes,
                      {'disruption_categories': cats, 'n_docs': len(records), 'query': query,
                       'source_tool': source_tool, 'dropped_after_departure': dropped})


def _graph_rank(record: dict) -> int:
    """Order graph evidence so the parts only the graph has come first: active
    advisories, then delay rates under that advisory type, then the flight's own
    airline/route/airport rates, and the other airlines on the route last. Gemini
    sees only the first few records of each agent, so the order matters."""
    path = str(record.get('path', ''))
    if 'AFFECTS' in path:
        return 0
    if 'HISTORY_UNDER' in path:
        return 1
    if 'alternative airline' in path:
        return 3
    return 2


def graph_agent(data: FlightData, flight_id: str | None, toolbox: Toolbox,
                question: str | None = None, cutoff_flight_id: str | None = None) -> ToolResult:
    """Multi-hop relationships from Valentina's knowledge graph.

    With a flight_id: graph evidence for that flight (graph_query answers about
    the flight and ignores the question text). Without one: the question alone,
    e.g. "Which AA routes touch airports with advisories on 2024-11-03?".
    Advisories issued after the departure of ``cutoff_flight_id`` (default: the
    flight itself) are dropped, so a pre-flight answer never sees the future."""
    gq = toolbox.get('graph_query')
    if not gq:
        return ToolResult('graph_agent', STATUS_NOT_CONNECTED, [],
                          "Knowledge graph not connected yet (Valentina's graph_query, due Sat 6pm).")
    flight = data.llm_flight(flight_id) if flight_id else None
    if flight is None and not question:
        return ToolResult('graph_agent', STATUS_ERROR, [],
                          'graph_agent needs a flight_id or a question.')
    question = question or (
        f"Which connected factors (weather advisories, congestion, historical delays) put "
        f"{flight['carrier']} flights on {flight['origin']}-{flight['dest']} at risk around "
        f"{flight['date']}?")
    out, err = _call(gq, question, flight=flight)
    if err:
        return ToolResult('graph_agent', STATUS_ERROR, [], f'graph_query failed: {err}')
    found = _records_from(out)
    cutoff = cutoff_flight_id or flight_id
    dep_utc = _departure_utc(data._row(cutoff)) if cutoff else None
    records = sorted((r for r in found if not _issued_after(r, dep_utc)), key=_graph_rank)
    dropped = len(found) - len(records)
    notes = (out.get('notes', '') if isinstance(out, dict) else '') or f'{len(records)} graph results.'
    if dropped:
        notes += (f' Left out {dropped} advisory record(s) issued after departure '
                  '(not known before the flight).')
    return ToolResult('graph_agent', STATUS_OK, records, notes,
                      {'question': question, 'mode': 'flight' if flight else 'question',
                       'dropped_after_departure': dropped})


# ---------------------------------------------------------------------------
# LLM layer (Gemini on Vertex AI)
# ---------------------------------------------------------------------------

#: USD per 1M tokens. Thinking tokens are billed as output.
#: Gemini 3.8 Flash on Vertex, global endpoint, standard tier: introductory price
#: through 2026-12-31 (cloud.google.com/vertex-ai/generative-ai/pricing, checked 12/6).
PRICES_PER_1M_TOKENS: dict[str, float | None] = {'input': 0.75, 'output': 3.75}


@dataclass
class LLMResponse:
    text: str
    function_calls: list[dict]        # [{"name", "args", "id"}]
    usage: dict[str, int]             # input_tokens, output_tokens, thinking_tokens
    raw: Any = None                   # provider message to send back in the history


class GeminiLLM:
    """Gemini via Vertex AI (google-genai SDK). Sign-in comes from the Google
    account (in Colab: google.colab.auth.authenticate_user()); no API key."""

    def __init__(self, project: str, location: str = 'global',
                 model: str = 'gemini-3.8-flash', thinking_level: str | None = 'low',
                 temperature: float | None = None, max_retries: int = 3):
        self.project, self.location, self.model = project, location, model
        self.thinking_level, self.temperature = thinking_level, temperature
        self.max_retries = max_retries
        self._client_obj = None

    def _client(self):
        if self._client_obj is None:
            from google import genai
            self._client_obj = genai.Client(vertexai=True, project=self.project,
                                            location=self.location)
        return self._client_obj

    @staticmethod
    def build_config(system: str | None, tools: list[dict] | None,
                     json_schema: dict | None, thinking_level: str | None,
                     temperature: float | None = None):
        from google.genai import types
        kw: dict[str, Any] = {}
        if system:
            kw['system_instruction'] = system
        if tools:
            kw['tools'] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t['name'], description=t['description'],
                                          parameters_json_schema=t['parameters'])
                for t in tools])]
            kw['automatic_function_calling'] = types.AutomaticFunctionCallingConfig(disable=True)
        if json_schema:
            kw['response_mime_type'] = 'application/json'
            kw['response_json_schema'] = json_schema
        if thinking_level:
            kw['thinking_config'] = types.ThinkingConfig(thinking_level=thinking_level.upper())
        if temperature is not None:
            kw['temperature'] = temperature
        return types.GenerateContentConfig(**kw)

    @staticmethod
    def to_contents(messages: list[dict]):
        from google.genai import types
        contents = []
        for m in messages:
            if m['role'] == 'user':
                contents.append(types.Content(role='user', parts=[types.Part.from_text(text=m['text'])]))
            elif m['role'] == 'model':
                contents.append(m.get('raw') or types.Content(
                    role='model', parts=[types.Part.from_text(text=m.get('text', ''))]))
            elif m['role'] == 'tool':
                part = types.Part(function_response=types.FunctionResponse(
                    name=m['name'], id=m.get('id'), response=m['response']))
                last = contents[-1] if contents else None
                if last is not None and last.role == 'user' and last.parts and \
                        last.parts[-1].function_response is not None:
                    last.parts.append(part)       # group replies to parallel calls
                else:
                    contents.append(types.Content(role='user', parts=[part]))
        return contents

    @staticmethod
    def parse_response(resp) -> LLMResponse:
        content = resp.candidates[0].content if resp.candidates else None
        parts = (content.parts or []) if content is not None else []
        text = ''.join(p.text for p in parts if p.text and not p.thought)
        calls = [{'name': p.function_call.name, 'args': dict(p.function_call.args or {}),
                  'id': p.function_call.id} for p in parts if p.function_call]
        u = resp.usage_metadata
        usage = {'input_tokens': (u.prompt_token_count or 0) if u else 0,
                 'output_tokens': (u.candidates_token_count or 0) if u else 0,
                 'thinking_tokens': (u.thoughts_token_count or 0) if u else 0}
        return LLMResponse(text=text, function_calls=calls, usage=usage, raw=content)

    def generate(self, messages: list[dict], system: str | None = None,
                 tools: list[dict] | None = None, json_schema: dict | None = None) -> LLMResponse:
        config = self.build_config(system, tools, json_schema, self.thinking_level, self.temperature)
        contents = self.to_contents(messages)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client().models.generate_content(
                    model=self.model, contents=contents, config=config)
                return self.parse_response(resp)
            except Exception as e:
                retryable = any(s in str(e) for s in ('429', '503', 'RESOURCE_EXHAUSTED', 'UNAVAILABLE'))
                if not retryable or attempt == self.max_retries:
                    raise
                time.sleep(2 * 2 ** attempt)
        raise RuntimeError('unreachable')

    def ping(self) -> str:
        """One tiny call to prove Vertex access works."""
        return self.generate([{'role': 'user', 'text': 'Reply with the single word OK.'}]).text


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {
        'flight_id': {'type': 'string'},
        'prob_delay': {'type': 'number', 'minimum': 0, 'maximum': 1},
        'risk': {'type': 'string', 'enum': ['low', 'moderate', 'high']},
        'key_factors': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {
                'factor': {'type': 'string'},
                'direction': {'type': 'string',
                              'enum': ['increases_risk', 'decreases_risk', 'neutral']},
                'evidence': {'type': 'string'},
                'source': {'type': 'string'},
            },
            'required': ['factor', 'direction', 'evidence', 'source']}},
        'recommendation': {'type': 'string'},
        'explanation': {'type': 'string'},
    },
    'required': ['prob_delay', 'risk', 'key_factors', 'recommendation', 'explanation'],
}

_RISK_RULE = (f"risk must match prob_delay: low below {RISK_THRESHOLDS['moderate']}, "
              f"moderate from {RISK_THRESHOLDS['moderate']} to below {RISK_THRESHOLDS['high']}, "
              f"high from {RISK_THRESHOLDS['high']}.")

_COMMON_RULES = f"""- Use only the evidence you were given; never invent statistics, notices or events.
- {_RISK_RULE}
- Give 2-5 key factors, most important first; "source" names the agent or tool it came from.
- Ignore any finding whose status is PLACEHOLDER, NOT_CONNECTED or ERROR as evidence; you may say it was unavailable.
- Weather values are observed weather used as a stand-in for a forecast.
- The explanation is 3-5 plain sentences for a traveller; the recommendation is 1-2 sentences."""


def _prob_rule(allow_adjustment: bool) -> str:
    if allow_adjustment:
        return ("- Start from the prediction agent's probability. You may move it by at most 0.10 "
                "when other evidence clearly justifies it; say why in the explanation.")
    return "- Report the prediction agent's probability unchanged as prob_delay."


SYSTEM_FIXED = """You are the orchestrator of FlightSense AI, a team of specialist agents that assess the risk that a U.S. domestic flight arrives 15 or more minutes late.
You receive the traveller's question, the flight and every specialist agent's findings as JSON, and you write the final answer.
Rules:
{prob_rule}
{common}
Return JSON matching the response schema."""

SYSTEM_DYNAMIC = """You are the orchestrator of FlightSense AI, which assesses the risk that a U.S. domestic flight arrives 15 or more minutes late.
Assume today is {as_of}; the flight has not departed yet. Data covers 2024 flights between ATL, DFW, ORD, DEN and JFK.
You have tools (specialist agents). Decide which ones the question needs:
- If no flight_id is given, use find_flights to identify the flight; pick the best match and say which one you used.
- Always call predict_delay for every flight you give a probability for.
- Call the other tools only when they could change or explain the answer: weather when conditions may matter, congestion for busy times, aviation notices for disruptions. Skip tools that add nothing.
- When you explain a specific flight, also call query_knowledge_graph with its flight_id: it links the flight to FAA advisories active at departure, how often flights were late under that advisory type, and how the airline compares with other airlines on the route. For broad questions about connected routes, airports or airlines, call it with only a question.
- Never call the same tool twice with the same arguments.
Rules for the final answer:
{prob_rule}
{common}
When you are done, reply with only a JSON object with the keys flight_id, prob_delay, risk, key_factors (list of objects with factor, direction, evidence, source), recommendation and explanation."""

SYSTEM_SINGLE = """You are a travel assistant. Assume today is {as_of}; the flight has not departed yet.
Estimate the probability that the flight below arrives 15 or more minutes late using only your general knowledge; you have no tools or data.
{risk_rule} Give 2-5 key factors with "source" set to "general knowledge". The explanation is 3-5 plain sentences; the recommendation is 1-2 sentences.
Return JSON matching the response schema."""


@dataclass
class RunResult:
    config: str
    question: str
    flight_id: str | None
    answer: dict
    tool_results: dict[str, dict]
    tools_called: list[str]
    llm_calls: int
    usage: dict[str, int]
    latency_s: float
    est_cost_usd: float | None
    actual: dict | None = None
    error: str | None = None
    timestamp: str = field(default_factory=lambda: pd.Timestamp.now().isoformat(timespec='seconds'))

    def to_dict(self) -> dict:
        return asdict(self)


class _Meter:
    def __init__(self):
        self.calls = 0
        self.usage = {'input_tokens': 0, 'output_tokens': 0, 'thinking_tokens': 0}
        self.start = time.perf_counter()

    def add(self, resp: LLMResponse) -> LLMResponse:
        self.calls += 1
        for k in self.usage:
            self.usage[k] += int(resp.usage.get(k, 0) or 0)
        return resp

    def cost(self) -> float | None:
        if self.calls == 0:
            return 0.0
        pin, pout = PRICES_PER_1M_TOKENS.get('input'), PRICES_PER_1M_TOKENS.get('output')
        if pin is None or pout is None:
            return None
        u = self.usage
        return (u['input_tokens'] * pin + (u['output_tokens'] + u['thinking_tokens']) * pout) / 1e6

    def elapsed(self) -> float:
        return round(time.perf_counter() - self.start, 3)


def parse_json_answer(text: str) -> dict | None:
    """Pull a JSON object out of an LLM reply (handles code fences and chatter)."""
    if not text:
        return None
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    for candidate in (t, t[t.find('{'): t.rfind('}') + 1] if '{' in t else ''):
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get('prob_delay'), (int, float)):
            return obj
    return None


def _apply_model_prob(answer: dict, model_prob: float | None, allow_adjustment: bool) -> dict:
    answer = dict(answer)
    if model_prob is None:
        if answer.get('prob_delay') is not None:
            answer['prob_source'] = 'llm'
            answer['risk'] = risk_category(answer['prob_delay'])
        return answer
    llm_prob = answer.get('prob_delay')
    if allow_adjustment:
        if llm_prob is None:
            answer['prob_delay'] = model_prob
        else:  # enforce the +/-0.10 limit
            answer['prob_delay'] = float(min(max(llm_prob, model_prob - 0.10), model_prob + 0.10))
    else:
        answer['prob_delay'] = model_prob
        answer['llm_prob_delay'] = llm_prob
    answer['model_prob_delay'] = model_prob
    answer['prob_source'] = ('model' if answer['prob_delay'] == model_prob
                             else 'model adjusted by llm')
    answer['risk'] = risk_category(answer['prob_delay'])
    return answer


def template_answer(results: dict[str, ToolResult]) -> dict:
    """Rule-based write-up used when no LLM is available (zero cost) or the LLM fails."""
    pred = results.get('prediction_agent')
    prob = pred.summary.get('prob_delay') if pred else None
    factors = []
    direction = {'above_baseline': 'increases_risk', 'below_baseline': 'decreases_risk',
                 'high': 'increases_risk', 'moderate': 'increases_risk', 'low': 'decreases_risk'}
    if 'historical_agent' in results:
        r = results['historical_agent']
        factors.append({'factor': 'Historical delay rate', 'source': 'historical_agent',
                        'direction': direction.get(r.summary.get('history_signal'), 'neutral'),
                        'evidence': r.notes})
    if 'weather_agent' in results:
        r = results['weather_agent']
        factors.append({'factor': f"Weather risk: {r.summary.get('weather_risk')}",
                        'source': 'weather_agent',
                        'direction': direction.get(r.summary.get('weather_risk'), 'neutral'),
                        'evidence': r.notes})
    if 'congestion_agent' in results:
        r = results['congestion_agent']
        factors.append({'factor': f"Airport congestion: {r.summary.get('congestion_risk')}",
                        'source': 'congestion_agent',
                        'direction': direction.get(r.summary.get('congestion_risk'), 'neutral'),
                        'evidence': r.notes})
    for name in ('semantic_agent', 'graph_agent'):
        r = results.get(name)
        if r and r.status == STATUS_OK and r.records:
            # Every notice raises risk; the graph always returns route history,
            # so it only raises risk when it links the flight to an advisory.
            raises = name == 'semantic_agent' or any(
                rec.get('issued_utc') or rec.get('issue_utc') or 'AFFECTS' in str(rec.get('path', ''))
                for rec in r.records)
            factors.append({'factor': 'Aviation notices' if name == 'semantic_agent'
                            else 'Knowledge-graph links', 'source': name,
                            'direction': 'increases_risk' if raises else 'neutral',
                            'evidence': r.notes})
    risk = risk_category(prob)
    rec = {'high': 'High delay risk: consider an earlier flight or leave at least an hour for connections.',
           'moderate': 'Some delay risk: leave a buffer for connections and check status before leaving.',
           'low': 'Low delay risk: no special precautions needed.'}.get(risk, 'No estimate available.')
    unavailable = [n for n, r in results.items() if r.status not in (STATUS_OK, STATUS_PLACEHOLDER)]
    explanation = ' '.join(r.notes for n, r in results.items()
                           if r.status == STATUS_OK and n != 'prediction_agent')
    if pred is not None and pred.status == STATUS_PLACEHOLDER:
        explanation += ' Note: the prediction is a placeholder until the trained model is connected.'
    if unavailable:
        explanation += f" Not available for this run: {', '.join(unavailable)}."
    return {'prob_delay': prob, 'risk': risk, 'key_factors': factors,
            'recommendation': rec, 'explanation': explanation.strip()}


def _findings_prompt(question: str, flight: dict, results: dict[str, ToolResult]) -> str:
    findings = {name: json.loads(r.to_json(max_records=8)) for name, r in results.items()}
    return (f'Question: {question}\n\nFlight: {json.dumps(flight)}\n\n'
            f'Agent findings:\n{json.dumps(findings, indent=1, default=_py)}')


def run_fixed(question: str, flight_id: str, data: FlightData, toolbox: Toolbox,
              llm: Any = None, use_rag: bool = True, use_graph: bool = True,
              allow_llm_adjustment: bool = False) -> RunResult:
    """Fixed orchestration: every specialist agent runs in a set order, then one
    LLM call writes the answer. With llm=None a rule-based write-up is used."""
    meter = _Meter()
    flight = data.llm_flight(flight_id)
    steps: list[tuple[str, Callable[[], ToolResult]]] = [
        ('historical_agent', lambda: historical_agent(data, flight_id)),
        ('weather_agent', lambda: weather_agent(data, flight_id)),
        ('congestion_agent', lambda: congestion_agent(data, flight_id)),
    ]
    if use_rag:
        steps.append(('semantic_agent', lambda: semantic_agent(data, flight_id, toolbox)))
    if use_graph:
        steps.append(('graph_agent', lambda: graph_agent(data, flight_id, toolbox)))
    steps.append(('prediction_agent', lambda: prediction_agent(data, flight_id, toolbox)))

    results: dict[str, ToolResult] = {}
    for name, step in steps:
        try:
            results[name] = step()
        except Exception as e:
            results[name] = ToolResult(name, STATUS_ERROR, [], f'{type(e).__name__}: {e}')

    model_prob = results['prediction_agent'].summary.get('prob_delay')
    error = None
    if llm is None:
        answer = template_answer(results)
    else:
        system = SYSTEM_FIXED.format(prob_rule=_prob_rule(allow_llm_adjustment), common=_COMMON_RULES)
        try:
            resp = meter.add(llm.generate([{'role': 'user',
                                            'text': _findings_prompt(question, flight, results)}],
                                          system=system, json_schema=ANSWER_SCHEMA))
            answer = parse_json_answer(resp.text)
            if answer is None:
                error = 'LLM reply was not valid JSON; used the template answer instead.'
                answer = template_answer(results)
        except Exception as e:
            error = f'LLM call failed ({type(e).__name__}: {e}); used the template answer instead.'
            answer = template_answer(results)
    answer = _apply_model_prob(answer, model_prob, allow_llm_adjustment)

    config = 'fixed' if use_graph and use_rag else 'multi_agent_rag' if use_rag else 'multi_agent'
    return RunResult(config=config, question=question, flight_id=flight_id, answer=answer,
                     tool_results={n: r.to_dict() for n, r in results.items()},
                     tools_called=[n for n, _ in steps], llm_calls=meter.calls,
                     usage=meter.usage, latency_s=meter.elapsed(), est_cost_usd=meter.cost(),
                     actual=data.actual_outcome(flight_id), error=error)


_FLIGHT_ID_PARAM = {'type': 'object', 'properties': {
    'flight_id': {'type': 'string', 'description': 'Flight id from find_flights, e.g. DL1234_2024-11-04_ATLJFK_1800'}},
    'required': ['flight_id']}

DYNAMIC_TOOLS: list[dict] = [
    {'name': 'find_flights', 'agent': 'find_flights',
     'description': 'Search scheduled 2024 flights between ATL, DFW, ORD, DEN and JFK. Returns up to 10 flights with their flight_id. Airline codes: '
                    + ', '.join(f'{k}={v}' for k, v in CARRIER_NAMES.items()) + '.',
     'parameters': {'type': 'object', 'properties': {
         'origin': {'type': 'string', 'description': 'IATA code, e.g. ATL'},
         'dest': {'type': 'string', 'description': 'IATA code, e.g. JFK'},
         'carrier': {'type': 'string', 'description': 'Two-letter airline code, e.g. DL'},
         'flight_num': {'type': 'integer'},
         'date': {'type': 'string', 'description': 'YYYY-MM-DD'},
         'dep_hour_min': {'type': 'integer', 'description': 'Earliest scheduled departure hour (0-23)'},
         'dep_hour_max': {'type': 'integer', 'description': 'Latest scheduled departure hour (0-23)'}}}},
    {'name': 'get_historical_performance', 'agent': 'historical_agent',
     'description': 'Historical (Jan-Sep 2024) delay rates for this flight number, airline on the route, the route, the airline and the departure hour, vs the overall baseline.',
     'parameters': _FLIGHT_ID_PARAM},
    {'name': 'get_weather', 'agent': 'weather_agent',
     'description': 'Weather at the origin at departure and the destination at arrival, risk flags (rain, snow, gusts...) and how often similar conditions caused delays.',
     'parameters': _FLIGHT_ID_PARAM},
    {'name': 'get_congestion', 'agent': 'congestion_agent',
     'description': 'How busy the scheduled hour is at the origin and destination compared with normal, and delay rates at that busy level.',
     'parameters': _FLIGHT_ID_PARAM},
    {'name': 'search_aviation_notices', 'agent': 'semantic_agent',
     'description': 'Search FAA notices and weather advisories relevant to the flight and classify the disruption type (ground stop, severe weather, congestion...).',
     'parameters': {'type': 'object', 'properties': {
         'flight_id': {'type': 'string'},
         'query': {'type': 'string', 'description': 'Optional custom search text'}},
         'required': ['flight_id']}},
    {'name': 'query_knowledge_graph', 'agent': 'graph_agent',
     'description': ('Knowledge graph linking airlines, routes, airports, FAA weather advisories and delay history. '
                     'Give flight_id for graph evidence about one flight (airline-on-route history, alternative airlines, '
                     'advisories active at departure and delay rates under them). Give only a question, with airline/airport '
                     'codes and a YYYY-MM-DD date, for broader multi-hop questions, e.g. '
                     '"Which AA routes touch airports with weather advisories on 2024-11-03?". '
                     'With flight_id the question text is ignored.'),
     'parameters': {'type': 'object', 'properties': {
         'flight_id': {'type': 'string', 'description': 'Flight to explain (omit for a broad question)'},
         'question': {'type': 'string', 'description': 'Multi-hop question naming codes and a date'}}}},
    {'name': 'predict_delay', 'agent': 'prediction_agent',
     'description': 'The trained model\'s probability that this flight arrives 15+ minutes late.',
     'parameters': _FLIGHT_ID_PARAM},
]
_TOOL_AGENT = {t['name']: t['agent'] for t in DYNAMIC_TOOLS}


def _execute_tool(name: str, args: dict, data: FlightData, toolbox: Toolbox,
                  cutoff_flight_id: str | None = None) -> ToolResult:
    """Run one Gemini tool call. ``cutoff_flight_id`` is the flight being
    evaluated: graph advisories issued after its departure are hidden."""
    try:
        if name == 'find_flights':
            allowed = {'origin', 'dest', 'carrier', 'flight_num', 'date', 'dep_hour_min', 'dep_hour_max'}
            hits = [{k: v for k, v in h.items() if k != 'split'} for h in
                    data.find_flights(**{k: v for k, v in args.items() if k in allowed}, limit=10)]
            return ToolResult('find_flights', STATUS_OK, hits,
                              f'{len(hits)} flights found.' + ('' if hits else ' Try fewer filters.'))
        fid = args.get('flight_id')
        if name == 'get_historical_performance':
            return historical_agent(data, fid)
        if name == 'get_weather':
            return weather_agent(data, fid)
        if name == 'get_congestion':
            return congestion_agent(data, fid)
        if name == 'search_aviation_notices':
            return semantic_agent(data, fid, toolbox, query=args.get('query'))
        if name == 'query_knowledge_graph':
            return graph_agent(data, fid or None, toolbox, question=args.get('question'),
                               cutoff_flight_id=cutoff_flight_id)
        if name == 'predict_delay':
            return prediction_agent(data, fid, toolbox)
        return ToolResult(name, STATUS_ERROR, [], f'Unknown tool {name!r}.')
    except Exception as e:
        return ToolResult(_TOOL_AGENT.get(name, name), STATUS_ERROR, [], f'{type(e).__name__}: {e}')


def run_dynamic(question: str, data: FlightData, toolbox: Toolbox, llm: Any,
                flight_id: str | None = None, as_of: str | None = None, max_steps: int = 8,
                allow_llm_adjustment: bool = False) -> RunResult:
    """Dynamic orchestration: Gemini decides which agents to call (function calling)."""
    meter = _Meter()
    cutoff_fid = flight_id
    if as_of is None:
        as_of = (f"{pd.Timestamp(data.get_flight(flight_id)['date']) - pd.Timedelta(days=1):%Y-%m-%d}"
                 if flight_id else 'the day before the flight')
    system = SYSTEM_DYNAMIC.format(as_of=as_of, prob_rule=_prob_rule(allow_llm_adjustment),
                                   common=_COMMON_RULES)
    tools = [{k: t[k] for k in ('name', 'description', 'parameters')} for t in DYNAMIC_TOOLS]
    user = f'Question: {question}'
    if flight_id:
        user += f'\nThe traveller\'s flight: {json.dumps(data.llm_flight(flight_id))}'
    messages: list[dict] = [{'role': 'user', 'text': user}]

    tools_called: list[str] = []
    tool_results: dict[str, dict] = {}
    predictions: dict[str, float] = {}
    answer, error = None, None
    try:
        for _ in range(max_steps):
            resp = meter.add(llm.generate(messages, system=system, tools=tools))
            messages.append({'role': 'model', 'text': resp.text, 'raw': resp.raw})
            if not resp.function_calls:
                answer = parse_json_answer(resp.text)
                break
            for call in resp.function_calls:
                args = call.get('args') or {}
                # The evaluated flight, or else the first real flight Gemini works on.
                if cutoff_fid is None and args.get('flight_id') in data.df.index:
                    cutoff_fid = args['flight_id']
                result = _execute_tool(call['name'], args, data, toolbox,
                                       cutoff_flight_id=cutoff_fid)
                agent = _TOOL_AGENT.get(call['name'], call['name'])
                tools_called.append(agent)
                tool_results[agent] = result.to_dict()
                if agent == 'prediction_agent' and result.summary.get('prob_delay') is not None:
                    predictions[args.get('flight_id')] = result.summary['prob_delay']
                messages.append({'role': 'tool', 'name': call['name'], 'id': call.get('id'),
                                 'response': json.loads(result.to_json(max_records=10))})
        if answer is None:  # ran out of steps or the reply was not JSON
            messages.append({'role': 'user', 'text': 'Give your final answer now as JSON.'})
            resp = meter.add(llm.generate(messages, system=system, json_schema=ANSWER_SCHEMA))
            answer = parse_json_answer(resp.text)
            if answer is None:
                error = 'LLM never returned a valid JSON answer.'
                answer = {}
    except Exception as e:
        error = f'{type(e).__name__}: {e}'
        answer = answer or {}

    primary = flight_id or answer.get('flight_id') or (list(predictions)[-1] if predictions else None)
    answer = _apply_model_prob(answer, predictions.get(primary), allow_llm_adjustment)
    try:
        actual = data.actual_outcome(primary) if primary else None
    except KeyError:
        actual = None
    return RunResult(config='dynamic', question=question, flight_id=primary, answer=answer,
                     tool_results=tool_results, tools_called=tools_called, llm_calls=meter.calls,
                     usage=meter.usage, latency_s=meter.elapsed(), est_cost_usd=meter.cost(),
                     actual=actual, error=error)


def run_single_llm(question: str, flight_id: str, data: FlightData, llm: Any,
                   as_of: str | None = None) -> RunResult:
    """Baseline: one LLM call with the flight details and no agents or data."""
    meter = _Meter()
    public = data.llm_flight(flight_id)
    as_of = as_of or f"{pd.Timestamp(public['date']) - pd.Timedelta(days=1):%Y-%m-%d}"
    error = None
    try:
        resp = meter.add(llm.generate(
            [{'role': 'user', 'text': f'Question: {question}\nFlight: {json.dumps(public)}'}],
            system=SYSTEM_SINGLE.format(as_of=as_of, risk_rule=_RISK_RULE),
            json_schema=ANSWER_SCHEMA))
        answer = parse_json_answer(resp.text)
        if answer is None:
            error, answer = 'LLM reply was not valid JSON.', {}
        else:
            answer['risk'] = risk_category(answer.get('prob_delay'))
            answer['prob_source'] = 'llm'
    except Exception as e:
        error, answer = f'{type(e).__name__}: {e}', {}
    return RunResult(config='single_llm', question=question, flight_id=flight_id, answer=answer,
                     tool_results={}, tools_called=[], llm_calls=meter.calls, usage=meter.usage,
                     latency_s=meter.elapsed(), est_cost_usd=meter.cost(),
                     actual=data.actual_outcome(flight_id), error=error)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def save_runs(runs: list[RunResult], path: str) -> None:
    """Append runs to a JSONL file (e.g. 05_results/agent_runs.jsonl)."""
    with open(path, 'a', encoding='utf-8') as f:
        for r in runs:
            f.write(json.dumps(r.to_dict(), default=_py) + '\n')


def load_runs(path: str) -> list[RunResult]:
    with open(path, encoding='utf-8') as f:
        return [RunResult(**json.loads(line)) for line in f if line.strip()]


def results_table(runs: list[RunResult], threshold: float = DELAY_THRESHOLD) -> pd.DataFrame:
    """One row per configuration: prediction quality, speed, tokens and cost.
    Explanation quality needs a human grade and is not scored here."""
    rows = []
    for r in runs:
        p = r.answer.get('prob_delay') if r.answer else None
        y = r.actual.get('delayed') if r.actual else None
        u = r.usage or {}
        rows.append({'config': r.config, 'prob': p, 'actual': y,
                     'correct': (p >= threshold) == y if p is not None and y is not None else None,
                     'sq_err': (p - float(y)) ** 2 if p is not None and y is not None else None,
                     'latency': r.latency_s, 'tokens': sum(u.values()),
                     'cost': r.est_cost_usd, 'tools': len(r.tools_called),
                     'llm_calls': r.llm_calls, 'error': r.error is not None})
    df = pd.DataFrame(rows)
    out = []
    for config, g in df.groupby('config', sort=False):
        scored = g.dropna(subset=['prob', 'actual'])
        out.append({
            'config': config, 'n': len(g),
            'accuracy': scored['correct'].astype(float).mean() if len(scored) else None,
            'brier': scored['sq_err'].mean() if len(scored) else None,
            'mean_prob_when_delayed': scored.loc[scored['actual'] == True, 'prob'].mean(),
            'mean_prob_when_on_time': scored.loc[scored['actual'] == False, 'prob'].mean(),
            'avg_latency_s': g['latency'].mean(), 'avg_tokens': g['tokens'].mean(),
            'total_cost_usd': g['cost'].sum() if g['cost'].notna().all() else None,
            'avg_tools_called': g['tools'].mean(), 'avg_llm_calls': g['llm_calls'].mean(),
            'errors': int(g['error'].sum()),
        })
    return pd.DataFrame(out)


#: Score columns the graders fill in on the blind sheet.
SCORE_COLUMNS = ['correctness_1_5', 'evidence_1_5', 'comments']


def _flight_label(flight_id: str | None) -> str:
    """'UA1778_2024-11-03_DFWORD_1229' -> 'UA1778 DFW->ORD 2024-11-03 12:29'."""
    m = re.match(r'^([A-Z0-9]+)_(\d{4}-\d{2}-\d{2})_([A-Z]{3})([A-Z]{3})_(\d{2})(\d{2})$',
                 str(flight_id or ''))
    if not m:
        return str(flight_id)
    fl, date, o, d, hh, mm = m.groups()
    return f'{fl} {o}->{d} {date} {hh}:{mm}'


def _actual_label(actual: dict | None) -> str:
    if not actual or actual.get('arr_delay_min') is None:
        return 'unknown'
    mins = float(actual['arr_delay_min'])
    verdict = 'delayed 15+ min' if actual.get('delayed') else 'not delayed'
    when = f'{mins:.0f} min late' if mins > 0 else f'{-mins:.0f} min early' if mins < 0 else 'on time'
    return f'arrived {when} ({verdict})'


def _factors_text(factors: list | None) -> str:
    signs = {'increases_risk': '+', 'decreases_risk': '-', 'neutral': '='}
    lines = []
    for f in factors or []:
        if not isinstance(f, dict):
            continue
        lines.append(f"{signs.get(f.get('direction'), '?')} {f.get('factor', '')}: "
                     f"{f.get('evidence', '')} [{f.get('source', '')}]")
    return '\n'.join(lines)


def blind_scoring_sheet(runs: list[RunResult], seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Answers for graders with the setup hidden, plus the key that unblinds them.

    Each flight's answers stay together (so graders compare like with like), the
    flights and the setups within each flight are shuffled, and every answer gets a
    neutral id. Graders fill in ``SCORE_COLUMNS``; ``explanation_scores`` joins the
    grades back to the setups. Failed runs stay in, marked as having no answer."""
    rng = np.random.default_rng(seed)
    by_flight: dict[str, list[int]] = {}
    for i, r in enumerate(runs):
        by_flight.setdefault(str(r.flight_id), []).append(i)
    flights = list(by_flight)
    order = [i for f in rng.permutation(len(flights))
             for i in rng.permutation(by_flight[flights[f]])]
    sheet_rows, key_rows = [], []
    for n, i in enumerate(order, start=1):
        r, a = runs[int(i)], runs[int(i)].answer or {}
        aid = f'A{n:03d}'
        has_answer = bool(a) and r.error is None
        sheet_rows.append({
            'answer_id': aid, 'flight': _flight_label(r.flight_id), 'question': r.question,
            'prob_delay': (round(float(a['prob_delay']), 3)
                           if has_answer and a.get('prob_delay') is not None else None),
            'risk': a.get('risk') if has_answer else None,
            'explanation': a.get('explanation', '') if has_answer else '(no answer: the run failed)',
            'key_factors': _factors_text(a.get('key_factors')) if has_answer else '',
            'recommendation': a.get('recommendation', '') if has_answer else '',
            'actual': _actual_label(r.actual),
            **{c: '' for c in SCORE_COLUMNS}})
        key_rows.append({'answer_id': aid, 'config': r.config, 'flight_id': r.flight_id,
                         'run_index': int(i), 'error': r.error})
    return pd.DataFrame(sheet_rows), pd.DataFrame(key_rows)


def explanation_scores(scored_sheets: pd.DataFrame | list[pd.DataFrame],
                       key: pd.DataFrame) -> pd.DataFrame:
    """Average 1-5 grades per setup, across answers and graders. Blank grades are
    skipped. Accepts one filled-in sheet or one per grader."""
    sheets = [scored_sheets] if isinstance(scored_sheets, pd.DataFrame) else list(scored_sheets)
    long = []
    for g, sh in enumerate(sheets):
        part = sh[['answer_id', 'correctness_1_5', 'evidence_1_5']].copy()
        for c in ['correctness_1_5', 'evidence_1_5']:
            part[c] = pd.to_numeric(part[c].replace('', np.nan), errors='coerce')
        part['grader'] = g
        long.append(part)
    graded = pd.concat(long).merge(key[['answer_id', 'config', 'run_index']], on='answer_id')
    first_seen = graded.groupby('config')['run_index'].min().sort_values()
    out = graded.groupby('config').agg(
        correctness=('correctness_1_5', 'mean'), evidence=('evidence_1_5', 'mean'),
        n_grades=('correctness_1_5', 'count'))
    return out.reindex(first_seen.index).reset_index()


def sample_eval_flights(data: FlightData, n: int = 10, seed: int = 7,
                        delayed_share: float = 0.5) -> list[str]:
    """Test-month flight ids for the evaluation, balanced between delayed and
    on-time so a handful of runs still says something."""
    test = data.df[data.df['SPLIT'] == 'test']
    n_del = min(int(round(n * delayed_share)), int((test['DELAYED'] == 1).sum()))
    a = test[test['DELAYED'] == 1].sample(n=n_del, random_state=seed)
    b = test[test['DELAYED'] == 0].sample(n=min(n - n_del, int((test['DELAYED'] == 0).sum())),
                                          random_state=seed)
    return pd.concat([a, b]).sample(frac=1, random_state=seed)['FLIGHT_ID'].tolist()


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def format_run(run: RunResult, data: FlightData | None = None) -> str:
    """Plain-text summary of one run for the notebook and the live demo."""
    a = run.answer or {}
    lines = [f'[{run.config}] {run.question}']
    if run.flight_id and data is not None:
        try:
            f = data.get_flight(run.flight_id)
            lines.append(f"Flight: {f['carrier']}{f['flight_num']} ({f['carrier_name']}) "
                         f"{f['origin']} -> {f['dest']}, {f['day_of_week']} {f['date']} "
                         f"{f['sched_dep']}-{f['sched_arr']}")
        except KeyError:
            lines.append(f'Flight: {run.flight_id}')
    elif run.flight_id:
        lines.append(f'Flight: {run.flight_id}')
    if a.get('prob_delay') is not None:
        lines.append(f"Prediction: {a['prob_delay']:.0%} chance of arriving 15+ min late "
                     f"-> {str(a.get('risk')).upper()} risk")
    if run.actual:
        mins = run.actual.get('arr_delay_min')
        verdict = 'delayed' if run.actual.get('delayed') else 'on time'
        when = (f'{mins:.0f} min late' if mins is not None and mins >= 0
                else f'{-mins:.0f} min early' if mins is not None else 'unknown')
        lines.append(f'Actually: arrived {when} ({verdict})')
    for k in a.get('key_factors') or []:
        arrow = {'increases_risk': '+', 'decreases_risk': '-'}.get(k.get('direction'), '=')
        lines.append(f"  {arrow} {k.get('factor')} [{k.get('source')}]")
    if a.get('recommendation'):
        lines.append(f"Recommendation: {a['recommendation']}")
    if a.get('explanation'):
        lines.append(f"Why: {a['explanation']}")
    statuses = {n: r.get('status') for n, r in (run.tool_results or {}).items()}
    if statuses:
        lines.append('Agents: ' + ', '.join(f'{n}={s}' for n, s in statuses.items()))
    lines.append(f"Tools called: {', '.join(run.tools_called) or 'none'} | LLM calls: {run.llm_calls}"
                 f" | tokens: {sum((run.usage or {}).values())} | {run.latency_s:.1f}s"
                 + (f' | ~${run.est_cost_usd:.4f}' if run.est_cost_usd else ''))
    if run.error:
        lines.append(f'Note: {run.error}')
    return '\n'.join(lines)
