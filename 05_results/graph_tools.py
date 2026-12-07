"""FlightSense knowledge-graph tool (Valentina).

Place beside flight_graph.pkl in 05_results. Main entry point: graph_query(question, flight=None).
No Gemini calls, so it uses no budget.
"""
import os
import re
import pickle

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_GRAPH_PATH = os.path.join(HERE, 'flight_graph.pkl')
_G = None

AIRPORT_TZ = {'ATL': 'America/New_York', 'DFW': 'America/Chicago', 'ORD': 'America/Chicago',
              'DEN': 'America/Denver', 'JFK': 'America/New_York'}
SRC_HIST = 'BTS on-time data, Jan-Sep 2024 (training months)'
SRC_ADV = 'FAA Center Weather Advisory (Iowa State Mesonet archive)'
MIN_FLIGHTS = 30   # ignore airline-route pairs with too few flights to trust the rate


def _graph():
    global _G
    if _G is None:
        if not os.path.exists(_GRAPH_PATH):
            raise FileNotFoundError('flight_graph.pkl is missing. Run 05_graphrag.ipynb first.')
        with open(_GRAPH_PATH, 'rb') as f:
            _G = pickle.load(f)
    return _G


def _pick(flight, *keys):
    for k in keys:
        if k in flight and flight[k] is not None and str(flight[k]) != '':
            return flight[k]
    return None


def _parse_flight(flight):
    carrier = _pick(flight, 'carrier', 'OP_UNIQUE_CARRIER')
    origin = _pick(flight, 'origin', 'ORIGIN')
    dest = _pick(flight, 'dest', 'DEST')
    date = _pick(flight, 'date', 'FL_DATE')
    dep = _pick(flight, 'sched_dep', 'CRS_DEP_TIME')
    if not all([carrier, origin, dest, date]):
        raise ValueError('flight needs carrier, origin, dest and date')
    date = pd.Timestamp(date).normalize()
    if dep is None:
        hh, mm = 12, 0
    elif isinstance(dep, str) and ':' in dep:
        hh, mm = (int(x) for x in dep.split(':')[:2])
    else:
        dep = int(float(dep))
        hh, mm = dep // 100, dep % 100
    local = date + pd.Timedelta(hours=hh, minutes=mm)
    if origin not in AIRPORT_TZ:
        raise ValueError(f'Unknown origin airport {origin}; graph covers {sorted(AIRPORT_TZ)}')
    dep_utc = local.tz_localize(AIRPORT_TZ[origin], ambiguous=True, nonexistent='shift_forward').tz_convert('UTC')
    return str(carrier), str(origin), str(dest), date, local, dep_utc


def _active_advisories(G, airport, t_utc):
    """Advisories for an airport issued before t_utc and still valid at t_utc (known at departure)."""
    out = []
    for adv_id, _, e in G.in_edges(f'airport:{airport}', data=True):
        if e.get('rel') != 'AFFECTS':
            continue
        a = G.nodes[adv_id]
        if a['issue_utc'] <= t_utc <= a['expire_utc']:
            out.append((adv_id, a))
    return out


def _advisories_on_date(G, airport, date):
    tz = AIRPORT_TZ[airport]
    start = pd.Timestamp(date).tz_localize(tz).tz_convert('UTC')
    end = start + pd.Timedelta(days=1)
    out = []
    for adv_id, _, e in G.in_edges(f'airport:{airport}', data=True):
        if e.get('rel') != 'AFFECTS':
            continue
        a = G.nodes[adv_id]
        if a['issue_utc'] < end and a['expire_utc'] >= start:
            out.append((adv_id, a))
    return out


def _advisory_records(G, airport, role, advisories):
    recs = []
    for adv_id, a in advisories:
        types = a['conditions']
        recs.append({
            'path': f"advisory {a['product_id']} -AFFECTS-> {airport} ({role}); types: {', '.join(types)}",
            'delay_rate': None,
            'issued_utc': str(a['issue_utc']),
            'expires_utc': str(a['expire_utc']),
            'text': a['narrative'][:300],
            'source': SRC_ADV,
        })
        for t in types:
            if G.has_edge(f'airport:{airport}', f'condition:{t}'):
                h = G.edges[f'airport:{airport}', f'condition:{t}']
                recs.append({
                    'path': f'{airport} -HISTORY_UNDER-> {t} advisories',
                    'delay_rate': h['delay_rate_during'],
                    'compare_no_advisory': h['delay_rate_normal'],
                    'flights': h['flights_during'],
                    'note': f"Departures from {airport} during {t} advisories were late {h['delay_rate_during']:.0%} "
                            f"of the time vs {h['delay_rate_normal']:.0%} with no advisory "
                            f"({h['flights_during']} flights; small samples are noisy).",
                    'source': SRC_HIST + ' + ' + SRC_ADV,
                })
    return recs


def flight_context(flight):
    """All graph evidence for one flight."""
    G = _graph()
    carrier, origin, dest, date, local, dep_utc = _parse_flight(flight)
    recs = []
    route = f'route:{origin}-{dest}'

    if G.has_edge(f'airline:{carrier}', route):
        e = G.edges[f'airline:{carrier}', route]
        recs.append({'path': f'{carrier} -OPERATES-> {origin}-{dest}', 'delay_rate': e['delay_rate'],
                     'flights': e['flights'], 'source': SRC_HIST})
    else:
        recs.append({'path': f'{carrier} -OPERATES-> {origin}-{dest}', 'delay_rate': None,
                     'note': 'No training-month history for this airline on this route.', 'source': SRC_HIST})

    if route in G:
        r = G.nodes[route]
        recs.append({'path': f'route {origin}-{dest} (all airlines)', 'delay_rate': r['delay_rate'],
                     'flights': r['flights'], 'source': SRC_HIST})
        others = []
        for al, _, e in G.in_edges(route, data=True):
            if e.get('rel') == 'OPERATES' and al != f'airline:{carrier}' and e['flights'] >= MIN_FLIGHTS:
                others.append((al.split(':')[1], e['delay_rate'], e['flights']))
        for code, rate, n in sorted(others, key=lambda x: x[1]):
            recs.append({'path': f'{code} -OPERATES-> {origin}-{dest} (alternative airline)',
                         'delay_rate': rate, 'flights': n, 'source': SRC_HIST})

    for ap, role in ((origin, 'origin'), (dest, 'destination')):
        if f'airport:{ap}' in G:
            a = G.nodes[f'airport:{ap}']
            recs.append({'path': f'airport {ap} ({role}), all departures', 'delay_rate': a['delay_rate'],
                         'flights': a['flights'], 'source': SRC_HIST})

    adv_o = _active_advisories(G, origin, dep_utc)
    adv_d = _active_advisories(G, dest, dep_utc) if dest in AIRPORT_TZ else []
    recs += _advisory_records(G, origin, 'origin', adv_o)
    recs += _advisory_records(G, dest, 'destination', adv_d)

    notes = (f'{carrier} {origin}->{dest} on {date.date()} at {local.strftime("%H:%M")} local '
             f'({dep_utc.strftime("%H:%M")} UTC). Active advisories at departure: '
             f'{len(adv_o)} at {origin}, {len(adv_d)} at {dest}. '
             'Delay rates are from Jan-Sep 2024; advisories count only if issued before departure.')
    return recs, notes


def routes_with_advisories(carrier, date, min_delay_rate=0.0):
    """Multi-hop: routes operated by `carrier` that touch an airport with an advisory on `date`,
    ranked by the airline's historical delay rate on that route."""
    G = _graph()
    date = pd.Timestamp(date).normalize()
    hit = {}
    for ap in AIRPORT_TZ:
        advs = _advisories_on_date(G, ap, date)
        if advs:
            hit[ap] = sorted({t for _, a in advs for t in a['conditions']})
    recs = []
    for _, route, e in G.out_edges(f'airline:{carrier}', data=True):
        r = G.nodes[route]
        touched = [ap for ap in (r['origin'], r['dest']) if ap in hit]
        if touched and e['flights'] >= MIN_FLIGHTS and e['delay_rate'] >= min_delay_rate:
            recs.append({
                'path': f"{carrier} -OPERATES-> {r['origin']}-{r['dest']} <-DEPARTS_FROM/ARRIVES_AT- "
                        + ', '.join(f'{ap} <-AFFECTS- advisory ({"/".join(hit[ap])})' for ap in touched),
                'delay_rate': e['delay_rate'], 'flights': e['flights'],
                'source': SRC_HIST + ' + ' + SRC_ADV,
            })
    return sorted(recs, key=lambda x: -x['delay_rate'])


def graph_query(question, flight=None):
    """Entry point for the agents. Returns {"tool", "status", "records", "notes"}."""
    G = _graph()
    if flight:
        recs, notes = flight_context(flight)
        return {'tool': 'graph_query', 'status': 'ok', 'records': recs, 'notes': notes}

    q = (question or '').upper()
    airlines = [n.split(':')[1] for n in G if n.startswith('airline:') and re.search(rf'\b{n.split(":")[1]}\b', q)]
    airports = [ap for ap in AIRPORT_TZ if re.search(rf'\b{ap}\b', q)]
    m = re.search(r'(20\d\d-\d\d-\d\d)', question or '')
    date = m.group(1) if m else None
    recs, notes = [], []

    for al in airlines:
        if date:
            r = routes_with_advisories(al, date)
            recs += r
            notes.append(f'{al}: {len(r)} routes touch an airport with an advisory on {date}.')
        else:
            for _, route, e in sorted(G.out_edges(f'airline:{al}', data=True), key=lambda x: -x[2]['delay_rate']):
                if e['flights'] < MIN_FLIGHTS:
                    continue
                recs.append({'path': f'{al} -OPERATES-> {route.split(":")[1]}', 'delay_rate': e['delay_rate'],
                             'flights': e['flights'], 'source': SRC_HIST})
    for ap in airports:
        a = G.nodes[f'airport:{ap}']
        recs.append({'path': f'airport {ap}, all departures', 'delay_rate': a['delay_rate'],
                     'flights': a['flights'], 'source': SRC_HIST})
        for _, cond, h in G.out_edges(f'airport:{ap}', data=True):
            if h.get('rel') == 'HISTORY_UNDER':
                recs.append({'path': f'{ap} -HISTORY_UNDER-> {cond.split(":")[1]} advisories',
                             'delay_rate': h['delay_rate_during'], 'compare_no_advisory': h['delay_rate_normal'],
                             'flights': h['flights_during'], 'source': SRC_HIST + ' + ' + SRC_ADV})
        if date:
            advs = _advisories_on_date(G, ap, date)
            recs += _advisory_records(G, ap, 'airport', advs)
            notes.append(f'{ap}: {len(advs)} advisories on {date}.')

    if not recs:
        return {'tool': 'graph_query', 'status': 'no_match', 'records': [],
                'notes': 'No airline/airport codes found. Pass a flight dict, or name codes like DL, ATL and a date YYYY-MM-DD.'}
    return {'tool': 'graph_query', 'status': 'ok', 'records': recs, 'notes': ' '.join(notes)}
