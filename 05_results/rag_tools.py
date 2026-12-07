"""
rag_tools.py - Semantic search over FAA Center Weather Advisories (CWAs) for the
FlightSense agents.

Owner: Matthew (semantic analysis / RAG)
Corpus: 05_results/cwa_2024_airport_advisories.csv (491 real 2024 FAA CWAs for
        ATL, DFW, DEN, ORD, JFK; saved by Stephen)

Functions flightsense_agents.connect_tools() picks up (Rohan's contract):
    search_docs(query, k=5)  -> [{"doc_id","title","source","date","text","score", ...}]
        Airports / dates / months named in the query become filters. Returns []
        when nothing matches, so the agent never gets unrelated advisories.
    classify_report(text)    -> {"category","airports","time_period","confidence","hazards"}
        Rule-based; categories: severe_weather_thunderstorms, winter_weather_icing,
        wind_and_turbulence, heavy_rain, low_visibility_ceilings,
        ground_stop_or_traffic_program, congestion_or_capacity, other.

Extra tools below return the team format:
    {"tool": str, "status": "ok" | "no_results" | "error",
     "records": list[dict], "notes": str}

No LLM / Gemini calls happen here. Retrieval is local TF-IDF over the advisory
text after the aviation shorthand is expanded into plain English (for example
"SEV TS" becomes "severe thunderstorm"), so queries in normal words still match.
Gemini only writes the final answer, in the agent layer.

Time handling
-------------
Advisory times in the CSV are UTC. Flight times from BTS are airport LOCAL time.
Tools take `times_are="local"` (default) or `"utc"`. Naive local times are
converted with the airport's time zone (ATL/JFK Eastern, ORD/DFW Central,
DEN Mountain).

Quick use
---------
    from rag_tools import advisories_for_flight, search_advisories
    advisories_for_flight("DFW", "ORD", "2024-11-03 12:30", "2024-11-03 15:10")
    search_advisories("severe thunderstorms with hail", airport="DFW", month=11)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DATA_PATH = Path(__file__).resolve().parent / "cwa_2024_airport_advisories.csv"

AIRPORT_TZ = {
    "ATL": "America/New_York",
    "JFK": "America/New_York",
    "ORD": "America/Chicago",
    "DFW": "America/Chicago",
    "DEN": "America/Denver",
}

# Aviation shorthand -> plain English. Order matters: longer tokens first.
ABBREV = [
    (r"\bTSRA\b", "thunderstorm rain"),
    (r"\bTS\b", "thunderstorm"),
    (r"\bCB\b", "cumulonimbus"),
    (r"\bSEV\b", "severe"),
    (r"\bMOD\b", "moderate"),
    (r"\bLGT\b", "light"),
    (r"\bEXTRM\b", "extreme"),
    (r"\bHVY\b", "heavy"),
    (r"\bPCPN\b|\bPRECIP\b", "precipitation"),
    (r"\bGR\b|\bHAIL\b", "hail"),
    (r"\bGS\b", "small hail"),
    (r"\bSFC\b", "surface"),
    (r"\bGUSTS?\b|\bG\d{2}KT\b", "gusts"),
    (r"\bLLWS\b", "low level wind shear"),
    (r"\bWS\b", "wind shear"),
    (r"\bTURB\b|\bTB\b", "turbulence"),
    (r"\bEMBD\b", "embedded"),
    (r"\bMOVG\b", "moving"),
    (r"\bFRQ\b", "frequent"),
    (r"\bLTL\b", "little"),
    (r"\bDECR\b", "decreasing"),
    (r"\bNMRS\b", "numerous"),
    (r"\bINVOF\b", "in vicinity of"),
    (r"\bPIREPS?\b", "pilot reports"),
    (r"\bCAT\b", "clear air turbulence"),
    (r"\bMTN WAVE\b", "mountain wave"),
    (r"\bICE\b|\bICG\b", "icing"),
    (r"\bMXD\b", "mixed"),
    (r"\bCLR\b", "clear"),
    (r"\bRIME\b", "rime"),
    (r"\bFZRA\b", "freezing rain"),
    (r"\bFZDZ\b", "freezing drizzle"),
    (r"\bFZRZ\b", "freezing rain"),
    (r"\bFZFG\b", "freezing fog"),
    (r"\bSNPL\b", "snow ice pellets"),
    (r"\bPL\b", "ice pellets"),
    (r"\bSLT\b", "sleet"),
    (r"\+SN\b", "heavy snow"),
    (r"-SN\b", "light snow"),
    (r"\bSN\b", "snow"),
    (r"\bBLSN\b", "blowing snow"),
    (r"\bLIFR\b", "low instrument flight rules"),
    (r"\bIFR\b", "instrument flight rules"),
    (r"\bMVFR\b", "marginal visual flight rules"),
    (r"\bCIGS?\b", "ceiling low clouds"),
    (r"\bVIS\b", "visibility"),
    (r"\bBR\b", "mist"),
    (r"\bFG\b", "fog"),
    (r"\bHZ\b", "haze"),
    (r"\bFU\b", "smoke"),
    (r"\bDZ\b", "drizzle"),
    (r"\bRA\b", "rain"),
    (r"\bSHRA\b", "rain showers"),
    (r"\bSM\b", "statute miles"),
    (r"\bBLW\b", "below"),
    (r"\bAOB\b", "at or below"),
    (r"\bABV\b", "above"),
    (r"\bBYD\b", "beyond"),
    (r"\bCONDS\b", "conditions"),
    (r"\bCONTG\b|\bCONT\b", "continuing"),
    (r"\bDVLPG\b", "developing"),
    (r"\bINCR\b", "increasing"),
    (r"\bINTST\b", "intensity"),
    (r"\bCOVG\b", "coverage"),
    (r"\bIMPR\b", "improving"),
    (r"\bEXP\b", "expected"),
    (r"\bEST\b", "estimated"),
    (r"\bPSBL\b|\bPOSS\b", "possible"),
    (r"\bOCNL\b", "occasional"),
    (r"\bFQT\b", "frequent"),
    (r"\bISOL\b", "isolated"),
    (r"\bSCT\b", "scattered"),
    (r"\bWDSPRD\b", "widespread"),
    (r"\bLOCLY\b", "locally"),
    (r"\bCONS\b", "continuous"),
    (r"\bMOV\b", "moving"),
    (r"\bTOPS\b", "cloud tops"),
    (r"\bFL(\d{3})\b", r"flight level \1"),
    (r"\bKT\b", "knots"),
    (r"\bPD\b", "period"),
    (r"\bRPRTD\b", "reported"),
    (r"\bACFT\b", "aircraft"),
    (r"\bADDN\b", "additional"),
    (r"\bSIGMET\b", "sigmet significant weather"),
    (r"\bAIRMET\b", "airmet"),
]
_ABBREV_RX = [(re.compile(p), r) for p, r in ABBREV]

# Hazard tags read from the narrative. The CSV's own `convective` column marks
# only 5 of 491 rows, so these regexes are the primary signal; the CSV flags are
# OR-ed in as a backup.
HAZARD_PATTERNS = {
    "thunderstorm": r"\bTS\b|\bTSRA\b|\bCB\b|CONVECTIVE|\bTSTMS?\b",
    "hail": r"\bHAIL\b|\bGR\b|\bGS\b",
    "strong_wind": r"\bGUSTS?\b|\d{2,3}\s?KT SFC|SFC GUSTS|\bLLWS\b|\bWS\b",
    "turbulence": r"\bTURB\b|\bTB\b|\bMTN WAVE\b|\bCAT\b",
    "icing": r"\bICE\b|\bICG\b|\bFZRA\b|\bFZDZ\b|\bFZRZ\b|\bFZFG\b",
    "winter_precip": r"\bSN\b|-SN\b|\+SN\b|\bSNPL\b|\bPL\b|\bSLT\b|\bBLSN\b",
    "low_visibility_ceiling": r"\bLIFR\b|\bIFR\b|\bCIGS?\b|\bVIS\b|\bFG\b|\bBR\b",
    "heavy_precip": r"\bHVY\b|\bEXTRM\b",
}
_HAZARD_RX = {k: re.compile(v) for k, v in HAZARD_PATTERNS.items()}
CSV_FLAG_TO_HAZARD = {
    "convective": "thunderstorm",
    "winter": "winter_precip",
    "turbulence": "turbulence",
    "visibility": "low_visibility_ceiling",
}

# Rough operational impact weights for ranking "how bad" an advisory is (0-1).
HAZARD_WEIGHT = {
    "thunderstorm": 1.0,
    "hail": 0.9,
    "icing": 0.8,
    "strong_wind": 0.7,
    "winter_precip": 0.7,
    "heavy_precip": 0.6,
    "low_visibility_ceiling": 0.5,
    "turbulence": 0.4,
}


# --------------------------------------------------------------------------- #
# Index (built once, lazily)
# --------------------------------------------------------------------------- #
def expand_abbreviations(text: str) -> str:
    """Turn FAA shorthand into plain English for search and for display."""
    out = f" {text} "
    for rx, rep in _ABBREV_RX:
        out = rx.sub(rep, out)
    return re.sub(r"\s+", " ", out).strip().lower()


def tag_hazards(narrative: str, row: dict | None = None) -> list[str]:
    tags = {k for k, rx in _HAZARD_RX.items() if rx.search(narrative.upper())}
    if row is not None:
        for col, tag in CSV_FLAG_TO_HAZARD.items():
            if bool(row.get(col, False)):
                tags.add(tag)
    return sorted(tags, key=lambda t: -HAZARD_WEIGHT[t])


def severity_score(narrative: str, hazards: Iterable[str]) -> float:
    """0-1 heuristic: worst hazard weight, bumped for SEV/EXTRM/WDSPRD wording."""
    hazards = list(hazards)
    base = max((HAZARD_WEIGHT[h] for h in hazards), default=0.2)
    up = narrative.upper()
    bump = 0.0
    if re.search(r"\bSEV\b|\bEXTRM\b", up):
        bump += 0.15
    if re.search(r"\bWDSPRD\b|\bFQT\b|\bCONS\b", up):
        bump += 0.05
    if re.search(r"\bISOL\b|\bPATCHY\b|\bOCNL\b|\bLGT\b", up):
        bump -= 0.05
    return round(float(np.clip(base * 0.85 + bump, 0, 1)), 3)


_INDEX: dict | None = None


def _load_index(path: Path = DATA_PATH) -> dict:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    df = pd.read_csv(path, sep=None, engine="python")
    df["issue_utc"] = pd.to_datetime(df["issue_utc"], utc=True)
    df["expire_utc"] = pd.to_datetime(df["expire_utc"], utc=True)
    df["airport"] = df["airport"].str.upper().str.strip()
    df["narrative"] = df["narrative"].fillna("").astype(str)
    # FAA sometimes issues TEST products; they are not real weather.
    df = df[~df["narrative"].str.contains(r"\bTEST\b", case=False)].copy()
    rows = df.to_dict("records")
    df["hazards"] = [tag_hazards(r["narrative"], r) for r in rows]
    df["severity"] = [severity_score(n, h) for n, h in zip(df["narrative"], df["hazards"])]
    df["plain_text"] = df["narrative"].map(expand_abbreviations)
    # Search text = plain English + hazard tags + airport, so "DFW storms" works.
    search_text = (
        df["plain_text"] + " " + df["hazards"].map(lambda h: " ".join(h).replace("_", " "))
        + " " + df["airport"].str.lower()
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    mat = vec.fit_transform(search_text)
    _INDEX = {"df": df.reset_index(drop=True), "vec": vec, "mat": mat}
    return _INDEX


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _result(tool: str, records: list[dict], notes: str, status: str | None = None) -> dict:
    if status is None:
        status = "ok" if records else "no_results"
    return {"tool": tool, "status": status, "records": records, "notes": notes}


def _to_utc(ts, airport: str | None, times_are: str) -> pd.Timestamp | None:
    if ts is None or (isinstance(ts, float) and np.isnan(ts)):
        return None
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        return t.tz_convert("UTC")
    if times_are == "utc":
        return t.tz_localize("UTC")
    tz = AIRPORT_TZ.get((airport or "").upper())
    if tz is None:
        raise ValueError(
            f"Don't know the time zone for airport {airport!r}; pass times_are='utc' "
            f"or a timezone-aware timestamp. Known: {sorted(AIRPORT_TZ)}"
        )
    return t.tz_localize(tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def _record(row: pd.Series, score: float | None = None, **extra) -> dict:
    tz = AIRPORT_TZ.get(row["airport"], "UTC")
    rec = {
        "product_id": row["product_id"],
        "airport": row["airport"],
        "issue_utc": row["issue_utc"].isoformat(),
        "expire_utc": row["expire_utc"].isoformat(),
        "issue_local": row["issue_utc"].tz_convert(tz).strftime("%Y-%m-%d %H:%M %Z"),
        "expire_local": row["expire_utc"].tz_convert(tz).strftime("%Y-%m-%d %H:%M %Z"),
        "hazards": list(row["hazards"]),
        "severity": float(row["severity"]),
        "narrative": row["narrative"],
        "plain_text": row["plain_text"],
        "source": "FAA Center Weather Advisory (CWA), 2024",
    }
    if score is not None:
        rec["relevance"] = round(float(score), 4)
    rec.update(extra)
    return rec


def _filter(df: pd.DataFrame, airport=None, month=None, hazard=None,
            start_utc=None, end_utc=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if airport:
        aps = [airport] if isinstance(airport, str) else list(airport)
        m &= df["airport"].isin([a.upper() for a in aps])
    if month:
        months = [month] if isinstance(month, int) else list(month)
        m &= df["issue_utc"].dt.month.isin(months)
    if hazard:
        hz = [hazard] if isinstance(hazard, str) else list(hazard)
        m &= df["hazards"].map(lambda h: any(x in h for x in hz))
    if start_utc is not None:
        m &= df["expire_utc"] >= start_utc
    if end_utc is not None:
        m &= df["issue_utc"] <= end_utc
    return df[m]


# --------------------------------------------------------------------------- #
# Public tools (what Rohan's agents call)
# --------------------------------------------------------------------------- #
def search_advisories(query: str, airport=None, month=None, hazard=None,
                      start=None, end=None, times_are: str = "local", k: int = 5) -> dict:
    """Free-text semantic search over the advisories, with optional filters.

    query    : plain English, e.g. "severe thunderstorms with hail" or "fog low ceilings"
    airport  : "DFW" or ["DFW", "ORD"]
    month    : 1-12 or a list
    hazard   : one of HAZARD_PATTERNS keys (e.g. "thunderstorm", "icing") or a list
    start/end: limit to advisories active in this window
    k        : number of records to return
    """
    tool = "search_advisories"
    try:
        idx = _load_index()
        df = idx["df"]
        ap0 = airport if isinstance(airport, str) else None
        s = _to_utc(start, ap0, times_are) if start is not None else None
        e = _to_utc(end, ap0, times_are) if end is not None else None
        sub = _filter(df, airport, month, hazard, s, e)
        if sub.empty:
            return _result(tool, [], "No advisories match those filters.")
        q = expand_abbreviations(query or "")
        sims = linear_kernel(idx["vec"].transform([q]), idx["mat"][sub.index]).ravel()
        # Blend text match with severity so ties go to the worse weather.
        score = 0.85 * sims + 0.15 * sub["severity"].to_numpy()
        order = np.argsort(-score)[:k]
        recs = [_record(sub.iloc[i], score[i]) for i in order if sims[i] > 0 or not query]
        notes = (f"Searched {len(sub)} of {len(df)} advisories after filters; "
                 f"ranked by TF-IDF match (85%) and severity (15%).")
        if not recs:
            notes += " No text match for the query; try broader words or drop filters."
        return _result(tool, recs, notes)
    except Exception as exc:  # never crash the agent loop
        return _result(tool, [], f"{type(exc).__name__}: {exc}", status="error")


def advisories_for_flight(origin: str, dest: str, dep_time, arr_time=None,
                          times_are: str = "local", window_hours: float = 2.0,
                          k: int = 5) -> dict:
    """Weather advisories in effect at the origin around departure and at the
    destination around arrival. This is the main evidence tool for
    "why was / might this flight be delayed?" questions.

    dep_time/arr_time: BTS-style local times by default ("2024-11-03 12:30").
                       If arr_time is missing, the arrival check is skipped.
    window_hours     : how far before/after each time to look.

    Each record has `leg` ("origin" or "destination"), `active_at_time` (the
    advisory was in force at the exact dep/arr time), `minutes_from_time`
    (0 if active, otherwise the gap), and `issued_before_departure`. Only
    advisories with issued_before_departure=True would be fair to use for a
    pre-flight prediction; the rest are fine for explaining a delay after the fact.
    """
    tool = "advisories_for_flight"
    try:
        df = _load_index()["df"]
        origin, dest = origin.upper(), dest.upper()
        missing = {origin, dest} - set(AIRPORT_TZ)
        if origin in missing and dest in missing:
            return _result(tool, [], f"Corpus has no advisories for {origin} or {dest} "
                                     f"(covers {sorted(AIRPORT_TZ)}).")

        def safe_utc(ts, ap):
            # Local time at an airport outside the corpus can't be converted; that
            # leg has no advisories anyway, so just skip it.
            if ts is None:
                return None
            if ap in missing and times_are != "utc" and pd.Timestamp(ts).tzinfo is None:
                return None
            t = _to_utc(ts, ap, times_are)
            return None if pd.isna(t) else t

        dep_utc = safe_utc(dep_time, origin)
        arr_utc = safe_utc(arr_time, dest)
        w = pd.Timedelta(hours=window_hours)
        recs = []
        legs = []
        if origin not in missing and dep_utc is not None:
            legs.append(("origin", origin, dep_utc))
        if dest not in missing and arr_utc is not None:
            legs.append(("destination", dest, arr_utc))
        if not legs:
            return _result(tool, [], "No usable time for the airport(s) in the corpus "
                                     "(need dep_time for origin / arr_time for destination).",
                           status="error")
        for leg, ap, t in legs:
            sub = _filter(df, airport=ap, start_utc=t - w, end_utc=t + w)
            for _, row in sub.iterrows():
                active = row["issue_utc"] <= t <= row["expire_utc"]
                if active:
                    gap = 0
                elif t < row["issue_utc"]:
                    gap = int((row["issue_utc"] - t).total_seconds() // 60)
                else:
                    gap = -int((t - row["expire_utc"]).total_seconds() // 60)
                recs.append(_record(
                    row, leg=leg, active_at_time=bool(active), minutes_from_time=gap,
                    issued_before_departure=(None if dep_utc is None
                                             else bool(row["issue_utc"] <= dep_utc)),
                ))
        # Active first, then worst weather, then closest in time.
        recs.sort(key=lambda r: (not r["active_at_time"], -r["severity"], abs(r["minutes_from_time"])))
        recs = recs[:k]
        notes = "Window +/-{}h around {}. ".format(window_hours, " and ".join(
            f"{'departure' if leg == 'origin' else 'arrival'} at {ap} ({t:%Y-%m-%d %H:%M} UTC)"
            for leg, ap, t in legs))
        if missing:
            notes += f"Corpus has no advisories for {sorted(missing)} (covers {sorted(AIRPORT_TZ)}). "
        if not recs:
            notes += "No advisories in effect near these times; weather advisories are not evidence for this flight."
        else:
            worst = max(recs, key=lambda r: r["severity"])
            notes += (f"{sum(r['active_at_time'] for r in recs)} active at the flight time; "
                      f"worst: {', '.join(worst['hazards']) or 'unclassified'} at {worst['airport']} "
                      f"(severity {worst['severity']}).")
        return _result(tool, recs, notes)
    except Exception as exc:
        return _result(tool, [], f"{type(exc).__name__}: {exc}", status="error")


def airport_weather_summary(airport: str, month=None, start=None, end=None,
                            times_are: str = "local") -> dict:
    """Counts of advisories by hazard for one airport (optionally a month or
    window). Use for "how often does DFW get thunderstorm advisories in
    November?" type questions. One record per hazard, worst first."""
    tool = "airport_weather_summary"
    try:
        df = _load_index()["df"]
        s = _to_utc(start, airport, times_are) if start is not None else None
        e = _to_utc(end, airport, times_are) if end is not None else None
        sub = _filter(df, airport=airport, month=month, start_utc=s, end_utc=e)
        if sub.empty:
            return _result(tool, [], f"No advisories for {airport} in that period.")
        exploded = sub.explode("hazards")
        recs = []
        for hz, g in exploded.groupby("hazards"):
            if pd.isna(hz):
                continue
            ex = g.sort_values("severity", ascending=False).iloc[0]
            recs.append({
                "airport": airport.upper(),
                "hazard": hz,
                "advisory_count": int(len(g)),
                "days_with_advisory": int(g["issue_utc"].dt.date.nunique()),
                "max_severity": float(g["severity"].max()),
                "example_product_id": ex["product_id"],
                "example_narrative": ex["narrative"],
            })
        recs.sort(key=lambda r: (-HAZARD_WEIGHT.get(r["hazard"], 0), -r["advisory_count"]))
        notes = (f"{len(sub)} advisories on {sub['issue_utc'].dt.date.nunique()} days. "
                 "One advisory can carry several hazards, so counts overlap.")
        return _result(tool, recs, notes)
    except Exception as exc:
        return _result(tool, [], f"{type(exc).__name__}: {exc}", status="error")


def format_context(result: dict, max_records: int = 5) -> str:
    """Turn a tool result into a short, citable text block for the Gemini prompt."""
    if result.get("status") != "ok":
        return f"[{result.get('tool')}] {result.get('status')}: {result.get('notes')}"
    lines = [f"[{result['tool']}] {result['notes']}"]
    for r in result["records"][:max_records]:
        if "narrative" in r:
            when = f"{r['issue_local']} to {r['expire_local']}"
            extra = ""
            if "leg" in r:
                extra = f" | {r['leg']}, {'ACTIVE at flight time' if r['active_at_time'] else f'{r['minutes_from_time']:+d} min from flight time'}"
            lines.append(
                f"- ({r['product_id']}) {r['airport']} {when}{extra} | hazards: "
                f"{', '.join(r['hazards']) or 'none'} | severity {r['severity']} | {r['plain_text']}"
            )
        else:
            lines.append(f"- {r}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Rohan's agent contract (flightsense_agents.py, TEAMMATE_TOOLS)
#   search_docs(query, k=5) -> [{"doc_id","title","source","date","text","score"}]
#   classify_report(text)   -> {"category","airports","time_period","confidence"}
# --------------------------------------------------------------------------- #
AIRPORT_ALIASES = {
    "ATL": [r"\bATL\b", r"\bATLANTA\b", r"HARTSFIELD"],
    "DFW": [r"\bDFW\b", r"\bDALLAS\b", r"FORT WORTH"],
    "ORD": [r"\bORD\b", r"O'?HARE", r"\bCHICAGO\b"],
    "DEN": [r"\bDEN\b", r"\bDENVER\b"],
    "JFK": [r"\bJFK\b", r"\bNEW YORK\b"],
}
_AIRPORT_ALIAS_RX = {a: re.compile("|".join(p)) for a, p in AIRPORT_ALIASES.items()}

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_NOT_AIRPORTS = {"FAA", "CWA", "UTC", "CST", "CDT", "EST", "EDT", "MST", "MDT", "AND", "THE",
                 "IFR", "VFR", "GDP", "ATC", "TMI", "NAS", "SFC", "FOR", "ARE", "BUT", "NOT"}
# Whole month words only (so "MARGINAL" or "DECREASING" don't count).
_MONTH_WORD = (r"\b(JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|"
               r"AUG(?:UST)?|SEPT?(?:EMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)\b")

# Rohan's weather_agent flag names -> words that match the advisory index.
_FLAG_SYNONYMS = {
    "thunderstorm": "thunderstorm convective cumulonimbus",
    "fog": "fog mist low visibility ceiling",
    "snow": "snow winter precip",
    "freezing_precip": "freezing rain drizzle icing",
    "strong_gusts": "gusts strong wind shear",
    "high_wind": "strong wind gusts",
    "heavy_rain": "heavy precipitation rain",
    "rain": "rain precipitation",
}

# Plain-English hazard words, so classify_report also works on non-FAA text.
_PLAIN_HAZARD_RX = {
    "thunderstorm": re.compile(r"THUNDER|CONVECTIVE|CUMULONIMBUS"),
    "hail": re.compile(r"\bHAIL"),
    "icing": re.compile(r"ICING|FREEZING"),
    "winter_precip": re.compile(r"\bSNOW|SLEET|ICE PELLETS"),
    "low_visibility_ceiling": re.compile(r"\bFOG\b|VISIBILITY|CEILING|\bMIST\b"),
    "turbulence": re.compile(r"TURBULENCE|MOUNTAIN WAVE"),
    "strong_wind": re.compile(r"GUST|WIND SHEAR|HIGH WIND|STRONG WIND"),
    "heavy_precip": re.compile(r"HEAVY (RAIN|PRECIP)|EXTREME PRECIP"),
}
_TRAFFIC_RX = re.compile(r"GROUND STOP|GROUND DELAY|\bGDP\b|\bGS\b PROGRAM|AFP|MILES.IN.TRAIL|\bMIT\b|TRAFFIC MANAGEMENT|ATCSCC")
_CONGESTION_RX = re.compile(r"CONGESTION|VOLUME|DEMAND|STAFFING|EQUIPMENT OUTAGE|RUNWAY CLOSURE")

# Hazard -> disruption category (worst first). Names are what the LLM will see.
CATEGORY_OF_HAZARD = [
    ("thunderstorm", "severe_weather_thunderstorms"),
    ("hail", "severe_weather_thunderstorms"),
    ("icing", "winter_weather_icing"),
    ("winter_precip", "winter_weather_icing"),
    ("strong_wind", "wind_and_turbulence"),
    ("turbulence", "wind_and_turbulence"),
    ("heavy_precip", "heavy_rain"),
    ("low_visibility_ceiling", "low_visibility_ceilings"),
]


def _parse_query(query: str) -> dict:
    """Pull airports, dates, months and clock times out of free text."""
    up = (query or "").upper()
    airports = [a for a, rx in _AIRPORT_ALIAS_RX.items() if rx.search(up)]
    dates = [pd.Timestamp(d).date() for d in re.findall(r"\b(20\d\d-\d\d-\d\d)\b", up)]
    for mon, day, yr in re.findall(_MONTH_WORD + r"\.?\s+(\d{1,2})(?:ST|ND|RD|TH)?\b(?:,?\s+(20\d\d))?", up):
        try:
            dates.append(pd.Timestamp(int(yr or 2024), _MONTHS[mon[:3]], int(day)).date())
        except ValueError:
            pass
    months = []
    if not dates:
        # "may" is too often a verb to count as a month on its own.
        months = sorted({_MONTHS[m[:3]] for m in re.findall(_MONTH_WORD, up) if m != "MAY"})
    flags = [f for f in _FLAG_SYNONYMS if re.search(rf"\b{f.upper()}\b", up)]
    # Uppercase 3-letter codes in the ORIGINAL text that we have no advisories for
    # (e.g. "LAX"), so a query about other airports doesn't get ours by mistake.
    other_codes = sorted(set(re.findall(r"\b[A-Z]{3}\b", query or "")) - set(AIRPORT_TZ) - _NOT_AIRPORTS)
    return {"airports": airports, "dates": dates, "months": months, "flags": flags,
            "other_airports": other_codes}


def _doc_text(row: pd.Series) -> str:
    """Compact, self-describing text (Rohan's agent keeps the first 600 chars)."""
    tz = AIRPORT_TZ.get(row["airport"], "UTC")
    s = row["issue_utc"].tz_convert(tz)
    e = row["expire_utc"].tz_convert(tz)
    end = e.strftime("%H:%M %Z") if e.date() == s.date() else e.strftime("%Y-%m-%d %H:%M %Z")
    hz = ", ".join(h.replace("_", " ") for h in row["hazards"]) or "unclassified"
    return (f"{row['airport']} weather advisory valid {s:%Y-%m-%d %H:%M} to {end}. "
            f"Hazards: {hz}. Severity {row['severity']:.2f}. "
            f"Plain English: {row['plain_text']}. Original: {row['narrative']}")


def search_docs(query: str, k: int = 5, day_window: int = 0) -> list[dict]:
    """Semantic search over the FAA weather advisories (Rohan's semantic_agent).

    Airports (codes or city names), dates ("2024-11-03", "Nov 3") and months in the
    query become hard filters. If the query names a date or airport and nothing
    matches, an EMPTY list comes back: the agent treats any notice as raising
    risk, so unrelated advisories must not leak in. Queries with no airport or
    date search all 488 advisories.

    day_window: extra days either side of a named date (0 = that local day only).
    """
    idx = _load_index()
    df = idx["df"]
    p = _parse_query(query)
    if p["other_airports"] and not p["airports"]:
        return []  # only airports outside the corpus were named
    sub = df
    if p["airports"]:
        sub = sub[sub["airport"].isin(p["airports"])]
    if p["dates"]:
        # Advisory counts for a day if it is in force at any point of that local day.
        keep = pd.Series(False, index=sub.index)
        for d in p["dates"]:
            for ap, g in sub.groupby("airport"):
                tz = AIRPORT_TZ.get(ap, "UTC")
                day0 = pd.Timestamp(d).tz_localize(tz) - pd.Timedelta(days=day_window)
                day1 = pd.Timestamp(d).tz_localize(tz) + pd.Timedelta(days=day_window + 1)
                hit = (g["issue_utc"] < day1.tz_convert("UTC")) & (g["expire_utc"] > day0.tz_convert("UTC"))
                keep.loc[g.index[hit.to_numpy()]] = True
        sub = sub[keep]
    elif p["months"]:
        sub = sub[sub["issue_utc"].dt.month.isin(p["months"])]
    if sub.empty:
        return []

    q = expand_abbreviations(query) + " " + " ".join(_FLAG_SYNONYMS[f] for f in p["flags"])
    sims = linear_kernel(idx["vec"].transform([q]), idx["mat"][sub.index]).ravel()
    # Airport + date filters leave only advisories for that flight's day, so every
    # hit is on-topic: lean on severity. Otherwise lean on the text match.
    filtered = bool(p["dates"])
    w_text = 0.5 if filtered else 0.85
    score = w_text * sims + (1 - w_text) * sub["severity"].to_numpy()
    order = [i for i in np.argsort(-score) if filtered or sims[i] > 0][:k]

    out = []
    for i in order:
        row = sub.iloc[i]
        tz = AIRPORT_TZ.get(row["airport"], "UTC")
        local = row["issue_utc"].tz_convert(tz)
        hz = ", ".join(h.replace("_", " ") for h in row["hazards"][:2]) or "weather"
        out.append({
            "doc_id": row["product_id"],
            "title": f"{row['airport']} advisory: {hz} ({local:%b %d %H:%M %Z})",
            "source": "FAA Center Weather Advisory (CWA), 2024",
            "date": f"{local:%Y-%m-%d}",
            "text": _doc_text(row),
            "score": round(float(score[i]), 4),
            # extras (ignored by the agent, handy for the LLM / debugging)
            "airport": row["airport"],
            "issue_utc": row["issue_utc"].isoformat(),
            "expire_utc": row["expire_utc"].isoformat(),
            "hazards": list(row["hazards"]),
            "severity": float(row["severity"]),
        })
    return out


def classify_report(text: str) -> dict:
    """Label one notice: disruption category, airports, time period, confidence.

    Rule-based (no LLM): works on raw FAA shorthand ("AREA SEV TS MOV...") and on
    the plain-English text search_docs returns.
    """
    raw = str(text or "")
    up = raw.upper()
    # Use only the original narrative for shorthand matching when present.
    orig = up.split("ORIGINAL:", 1)[1] if "ORIGINAL:" in up else up
    hazards = set(tag_hazards(orig)) | {h for h, rx in _PLAIN_HAZARD_RX.items() if rx.search(up)}

    airports = [a for a, rx in _AIRPORT_ALIAS_RX.items() if rx.search(up)]

    m = re.search(r"VALID (\d{4}-\d\d-\d\d \d\d:\d\d) TO ((?:\d{4}-\d\d-\d\d )?\d\d:\d\d [A-Z]{3})", up)
    if m:
        time_period = f"{m.group(1)} to {m.group(2)}".replace(" TO ", " to ")
    else:
        z = re.findall(r"\b(\d{6}Z|\d{2}Z)\b", up)
        d = re.findall(r"\b20\d\d-\d\d-\d\d\b", up)
        time_period = (", ".join(d[:2]) + (" " if d and z else "") + ("until " + z[-1] if z else "")) or "unspecified"

    if _TRAFFIC_RX.search(up):
        category, conf = "ground_stop_or_traffic_program", 0.85
    elif hazards:
        category = next(c for h, c in CATEGORY_OF_HAZARD if h in hazards)
        conf = 0.6 + 0.3 * max(HAZARD_WEIGHT[h] for h in hazards)
        if re.search(r"\bSEV\b|SEVERE|\bEXTRM\b|EXTREME", orig):
            conf += 0.05
        # Many unrelated hazards in one notice = less certain about the main one.
        if len({c for h, c in CATEGORY_OF_HAZARD if h in hazards}) > 2:
            conf -= 0.1
    elif _CONGESTION_RX.search(up):
        category, conf = "congestion_or_capacity", 0.6
    else:
        category, conf = "other", 0.3
    return {
        "category": category,
        "airports": airports,
        "time_period": time_period,
        "confidence": round(float(min(conf, 0.95)), 2),
        "hazards": sorted(hazards, key=lambda h: -HAZARD_WEIGHT[h]),
    }


# Registry so the orchestrator can list/call tools by name.
TOOLS = {
    "search_advisories": search_advisories,
    "advisories_for_flight": advisories_for_flight,
    "airport_weather_summary": airport_weather_summary,
}

TOOL_DESCRIPTIONS = {
    "search_advisories": "Free-text search of 2024 FAA weather advisories (ATL, DFW, DEN, ORD, JFK). Args: query, airport, month, hazard, start, end, k.",
    "advisories_for_flight": "Advisories in effect at origin near departure and destination near arrival. Args: origin, dest, dep_time, arr_time (local), window_hours, k.",
    "airport_weather_summary": "Count of advisories by hazard type for one airport and period. Args: airport, month, start, end.",
}


def run_tool(name: str, **kwargs) -> dict:
    """Call a tool by name; unknown names return an error result instead of raising."""
    fn = TOOLS.get(name)
    if fn is None:
        return _result(name, [], f"Unknown tool. Options: {sorted(TOOLS)}", status="error")
    return fn(**kwargs)


if __name__ == "__main__":
    import json
    r = advisories_for_flight("DFW", "ORD", "2024-11-03 12:30", "2024-11-03 15:10")
    print(format_context(r))
    print(json.dumps(r, indent=2)[:1500])
