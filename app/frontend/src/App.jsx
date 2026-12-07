import { useEffect, useState } from 'react'

const AIRPORTS = ['ATL', 'DFW', 'ORD', 'DEN', 'JFK']
const QUICK = [
  { label: 'Stormy: UA1778 DFW→ORD, Nov 3', id: 'UA1778_2024-11-03_DFWORD_1229' },
  { label: 'Calm: AA328 DFW→ORD, Nov 12', id: 'AA328_2024-11-12_DFWORD_0835' },
  { label: 'Fog: F9 1441 ATL→ORD, Nov 11', id: 'F91441_2024-11-11_ATLORD_0705' },
]
const MODES = [
  { key: 'fixed', label: 'Fixed', help: 'Every agent runs in order. Works without Gemini (template write-up).' },
  { key: 'dynamic', label: 'Dynamic', help: 'Gemini picks the agents. Needs Gemini. Can find the flight from your question.' },
  { key: 'single', label: 'Single LLM', help: 'Baseline: Gemini with no agents or data. Needs Gemini.' },
]

// Empty in local dev (Vite proxies /api to :8000); set VITE_API_URL on Vercel to the hosted API.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

async function api(path, opts) {
  const r = await fetch(API_BASE + path, opts)
  const body = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`)
  return body
}

const pct = (p) => (p == null ? '–' : `${Math.round(p * 100)}%`)
const arrow = (d) => (d === 'increases_risk' ? '▲' : d === 'decreases_risk' ? '▼' : '•')

function Status({ status }) {
  if (!status) return <div className="status">Connecting to API…</div>
  const tools = status.tools || {}
  return (
    <div className="status">
      <span className={status.flights_loaded ? 'pill ok' : 'pill bad'}>
        Flights: {status.flights_loaded ? status.flights_loaded.toLocaleString() : 'not loaded'}
      </span>
      {Object.entries(tools).map(([k, v]) => (
        <span key={k} className={v === 'CONNECTED' ? 'pill ok' : 'pill warn'} title={v}>{k}</span>
      ))}
      <span className={status.gemini ? 'pill ok' : 'pill warn'}>Gemini: {status.gemini ? 'on' : 'off'}</span>
      {Object.keys(status.errors || {}).length > 0 && (
        <details className="errs">
          <summary>{Object.keys(status.errors).length} setup issue(s)</summary>
          {Object.entries(status.errors).map(([k, v]) => (
            <div key={k}><b>{k}</b><pre>{v}</pre></div>
          ))}
        </details>
      )}
    </div>
  )
}

function FlightFinder({ onPick, selected }) {
  const [origin, setOrigin] = useState('DFW')
  const [dest, setDest] = useState('ORD')
  const [date, setDate] = useState('2024-11-03')
  const [carrier, setCarrier] = useState('')
  const [rows, setRows] = useState([])
  const [err, setErr] = useState('')

  const search = async () => {
    setErr('')
    const qs = new URLSearchParams({ origin, dest, date, carrier })
    try { setRows(await api(`/api/flights?${qs}`)) } catch (e) { setErr(e.message); setRows([]) }
  }

  return (
    <section className="card">
      <h2>1. Pick a flight</h2>
      <div className="quick">
        {QUICK.map((q) => (
          <button key={q.id} className={selected === q.id ? 'chip on' : 'chip'} onClick={() => onPick(q.id)}>{q.label}</button>
        ))}
      </div>
      <div className="row">
        <label>From<select value={origin} onChange={(e) => setOrigin(e.target.value)}>{AIRPORTS.map((a) => <option key={a}>{a}</option>)}</select></label>
        <label>To<select value={dest} onChange={(e) => setDest(e.target.value)}>{AIRPORTS.map((a) => <option key={a}>{a}</option>)}</select></label>
        <label>Date<input type="date" min="2024-01-01" max="2024-12-31" value={date} onChange={(e) => setDate(e.target.value)} /></label>
        <label>Airline<input placeholder="UA, AA…" value={carrier} maxLength={2} onChange={(e) => setCarrier(e.target.value.toUpperCase())} /></label>
        <button onClick={search}>Search</button>
      </div>
      {err && <p className="error">{err}</p>}
      {rows.length > 0 && (
        <table className="flights">
          <thead><tr><th>Flight</th><th>Route</th><th>Date</th><th>Dep–Arr</th><th>Split</th></tr></thead>
          <tbody>
            {rows.map((f) => (
              <tr key={f.flight_id} className={selected === f.flight_id ? 'sel' : ''} onClick={() => onPick(f.flight_id)}>
                <td>{f.carrier}{f.flight_num} <small>{f.carrier_name}</small></td>
                <td>{f.origin}→{f.dest}</td>
                <td>{f.day_of_week?.slice(0, 3)} {f.date}</td>
                <td>{f.sched_dep}–{f.sched_arr}</td>
                <td>{f.split}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {selected && <p className="muted">Selected: <code>{selected}</code></p>}
    </section>
  )
}

function Result({ run }) {
  const a = run.answer || {}
  const f = run.flight
  return (
    <section className="card result">
      <div className="headline">
        <div className={`prob risk-${a.risk}`}>
          <div className="big">{pct(a.prob_delay)}</div>
          <div>{a.risk ? `${a.risk} risk` : 'no risk level'}</div>
        </div>
        <div>
          {f && <h3>{f.carrier}{f.flight_num} {f.carrier_name} · {f.origin}→{f.dest} · {f.day_of_week} {f.date} {f.sched_dep}</h3>}
          <p className="muted">[{run.config}] {run.question}</p>
          {run.actual && (
            <p className={run.actual.delayed ? 'actual late' : 'actual ontime'}>
              Actually: {run.actual.arr_delay_min > 0 ? `arrived ${Math.round(run.actual.arr_delay_min)} min late` : `arrived ${Math.abs(Math.round(run.actual.arr_delay_min))} min early`}
              {' '}({run.actual.delayed ? 'delayed 15+' : 'not delayed'})
            </p>
          )}
        </div>
      </div>
      {run.error && <p className="error">{run.error}</p>}
      {a.explanation && <p className="expl">{a.explanation}</p>}
      {(a.key_factors || []).length > 0 && (
        <>
          <h4>Key factors</h4>
          <ul className="factors">
            {a.key_factors.map((k, i) => (
              <li key={i} className={k.direction}>
                <span className="dir">{arrow(k.direction)}</span>
                <div><b>{k.factor}</b> {k.evidence && <span>{k.evidence}</span>} {k.source && <code>{k.source}</code>}</div>
              </li>
            ))}
          </ul>
        </>
      )}
      {a.recommendation && <p className="rec"><b>Recommendation:</b> {a.recommendation}</p>}
      <p className="meta">
        Tools called: {(run.tools_called || []).join(', ') || 'none'} · LLM calls: {run.llm_calls ?? 0} ·
        {' '}{run.latency_s != null ? `${run.latency_s.toFixed(1)} s` : ''}
        {run.est_cost_usd != null ? ` · ~$${run.est_cost_usd.toFixed(4)}` : ''}
      </p>
      <details>
        <summary>What each agent returned</summary>
        {Object.entries(run.tool_results || {}).map(([name, r]) => (
          <div key={name} className="tool">
            <b>{name}</b> <span className={r.status === 'OK' ? 'pill ok' : 'pill warn'}>{r.status}</span>
            <p>{r.notes}</p>
            {r.records?.length > 0 && <details><summary>{r.records.length} record(s)</summary><pre>{JSON.stringify(r.records, null, 2)}</pre></details>}
          </div>
        ))}
      </details>
    </section>
  )
}

function AdvisorySearch() {
  const [q, setQ] = useState('weather advisories affecting DFW around 2024-11-03; conditions: thunderstorm')
  const [docs, setDocs] = useState(null)
  const [err, setErr] = useState('')
  const go = async () => {
    setErr('')
    try { setDocs(await api(`/api/advisories?q=${encodeURIComponent(q)}&k=5`)) } catch (e) { setErr(e.message) }
  }
  return (
    <section className="card">
      <h2>FAA advisory search (semantic agent only)</h2>
      <p className="muted">Calls rag_tools.search_docs + classify_report directly. Works even without the flight table.</p>
      <div className="row"><input className="grow" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} /><button onClick={go}>Search</button></div>
      {err && <p className="error">{err}</p>}
      {docs && docs.length === 0 && <p className="muted">No advisories match (by design, nothing is returned when nothing applies).</p>}
      {docs?.map((d) => (
        <div key={d.doc_id} className="doc">
          <div><b>{d.title}</b> <span className="pill">{d.classification?.category}</span> <small>score {d.score?.toFixed(2)} · confidence {d.classification?.confidence}</small></div>
          <p>{d.text}</p>
        </div>
      ))}
    </section>
  )
}

export default function App() {
  const [status, setStatus] = useState(null)
  const [tab, setTab] = useState('agents')
  const [flightId, setFlightId] = useState('')
  const [question, setQuestion] = useState('Will this flight arrive 15 or more minutes late, and why?')
  const [mode, setMode] = useState('fixed')
  const [loading, setLoading] = useState(false)
  const [run, setRun] = useState(null)
  const [err, setErr] = useState('')

  useEffect(() => { api('/api/status').then(setStatus).catch((e) => setErr(`API not reachable: ${e.message}`)) }, [])

  const ask = async () => {
    setLoading(true); setErr(''); setRun(null)
    try {
      setRun(await api('/api/ask', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, flight_id: flightId || null, mode }),
      }))
    } catch (e) { setErr(e.message) } finally { setLoading(false) }
  }

  return (
    <div className="wrap">
      <header>
        <h1>FlightSense AI <small>local tester</small></h1>
        <Status status={status} />
      </header>
      <nav>
        <button className={tab === 'agents' ? 'tab on' : 'tab'} onClick={() => setTab('agents')}>Ask the agents</button>
        <button className={tab === 'adv' ? 'tab on' : 'tab'} onClick={() => setTab('adv')}>Advisory search</button>
      </nav>
      {tab === 'agents' ? (
        <>
          <FlightFinder onPick={setFlightId} selected={flightId} />
          <section className="card">
            <h2>2. Ask</h2>
            <textarea rows={2} value={question} onChange={(e) => setQuestion(e.target.value)} />
            <div className="modes">
              {MODES.map((m) => (
                <label key={m.key} className={mode === m.key ? 'mode on' : 'mode'}>
                  <input type="radio" name="mode" checked={mode === m.key} onChange={() => setMode(m.key)} />
                  <b>{m.label}</b><span>{m.help}</span>
                </label>
              ))}
            </div>
            <button className="primary" disabled={loading} onClick={ask}>{loading ? 'Agents working…' : 'Ask'}</button>
            {err && <p className="error">{err}</p>}
          </section>
          {run && <Result run={run} />}
        </>
      ) : <AdvisorySearch />}
    </div>
  )
}
