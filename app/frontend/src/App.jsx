import { useEffect, useRef, useState } from 'react'
import { CITY, parseQuestion, toMinutes } from './parse.js'

const AIRPORTS = ['ATL', 'DFW', 'ORD', 'DEN', 'JFK']
const EXAMPLES = [
  { label: '⛈ Stormy day', q: 'Will United 1778 from Dallas to Chicago on Nov 3 be late?', id: 'UA1778_2024-11-03_DFWORD_1229' },
  { label: '☀️ Calm day', q: 'Will American 328 from Dallas to Chicago on Nov 12 be late?', id: 'AA328_2024-11-12_DFWORD_0835' },
  { label: '🌫 Foggy morning', q: 'Will Frontier 1441 from Atlanta to Chicago on Nov 11 be late?', id: 'F91441_2024-11-11_ATLORD_0705' },
]
const MODES = [
  { key: 'fixed', label: 'All agents' },
  { key: 'dynamic', label: 'Gemini picks agents' },
  { key: 'single', label: 'Gemini only' },
]
const AGENT_NAMES = {
  historical_agent: 'Flight history', weather_agent: 'Weather', congestion_agent: 'Airport traffic',
  semantic_agent: 'FAA alerts', graph_agent: 'Knowledge graph', prediction_agent: 'Delay model',
}

// Empty in local dev (Vite proxies /api to :8000); set VITE_API_URL on Vercel to the hosted API.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

async function api(path, opts) {
  const r = await fetch(API_BASE + path, opts)
  const body = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`)
  return body
}

const pct = (p) => (p == null ? '–' : `${Math.round(p * 100)}%`)
const words = (s) => String(s || '').replace(/_/g, ' ')
const niceDate = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })
// Advisory text is "<header>. Plain English: <text>. Original: <raw>"; keep the plain part.
const plain = (t) => { const m = String(t || '').match(/plain english:\s*(.*?)(?:\s*original:|$)/i); return m ? m[1] : t }
const flightName = (f) => `${f.carrier_name?.replace(/ (Airlines|Air Lines|Airways)$/, '') || f.carrier} ${f.flight_num}`

// Short, plain reasons built from each agent's records (falls back to the agent's own text).
function reasons(run) {
  const tr = run.tool_results || {}
  const dir = {}
  ;(run.answer?.key_factors || []).forEach((k) => { dir[k.source] = k.direction })
  const out = []

  const w = tr.weather_agent?.records
  if (w?.length) {
    out.push({
      label: 'Weather', dir: dir.weather_agent,
      text: w.map((r) => `${CITY[r.airport] || r.airport}: ${words(r.conditions).toLowerCase()}${r.flags?.length ? `, ${r.flags.map(words).join(', ')}` : ''}`).join(' · '),
    })
  }
  const s = tr.semantic_agent
  if (s) {
    const recs = s.records || []
    out.push({
      label: 'FAA alerts', dir: dir.semantic_agent || (recs.length ? 'increases_risk' : 'decreases_risk'),
      text: recs.length
        ? recs.map((r) => `${r.airport}: ${(r.hazards?.length ? r.hazards : [r.category]).map(words).join(', ')}`).join(' · ')
        : 'None',
    })
  }
  const c = tr.congestion_agent?.records
  if (c?.length) {
    out.push({
      label: 'Airport traffic', dir: dir.congestion_agent,
      text: c.map((r) => `${r.airport} ${r.busy_level}`).join(' · '),
    })
  }
  const h = tr.historical_agent?.records
  if (h?.length) {
    const same = h.find((r) => r.metric === 'same_flight_number' && r.rate != null && r.n >= 5)
    const route = h.find((r) => r.metric === 'airline_on_route' && r.rate != null)
    const base = h.find((r) => r.metric === 'overall_baseline' && r.rate != null)
    const text = same
      ? `This flight was late ${pct(same.rate)} of the time`
      : route ? `This airline on this route was late ${pct(route.rate)} of the time` : null
    if (text) out.push({ label: 'History', dir: dir.historical_agent, text: base ? `${text} (average ${pct(base.rate)})` : text })
  }
  if (!out.length) {
    ;(run.answer?.key_factors || []).forEach((k) => out.push({ label: k.factor, dir: k.direction, text: (k.evidence || '').split('. ')[0] }))
  }
  return out
}

// Placeholder examples; pressing Tab in an empty box fills them in.
const ASK_EXAMPLE = 'Will United 1778 from Dallas to Chicago on Nov 3 be late?'
const ALERT_EXAMPLE = 'fog in Atlanta on Nov 11'

function Connection({ status, err }) {
  if (status) return <span className="conn ok">● Ready</span>
  if (err) return <span className="conn bad">● Can't reach the server</span>
  return <span className="conn wait">● Waking up the server (up to a minute)…</span>
}

function Result({ run }) {
  const a = run.answer || {}
  const f = run.flight
  const late = run.actual?.arr_delay_min
  return (
    <section className="card result">
      {f && <div className="flight-line">{flightName(f)} · {CITY[f.origin]} → {CITY[f.dest]} · {niceDate(f.date)} · {f.sched_dep}</div>}
      <div className="headline">
        <div className={`prob risk-${a.risk || 'none'}`}>
          <div className="big">{pct(a.prob_delay)}</div>
          <div className="risk">{a.risk ? `${a.risk} risk` : ''}</div>
        </div>
        <div>
          <p className="lead">chance of arriving <b>15+ minutes late</b></p>
          {a.recommendation && <p className="rec">{a.recommendation.replace(/^[^:]*:\s*/, '').replace(/^./, (c) => c.toUpperCase())}</p>}
        </div>
      </div>

      {run.error && <p className="error">{run.error}</p>}

      <ul className="reasons">
        {reasons(run).map((r) => (
          <li key={r.label} className={r.dir}>
            <span className="dir">{r.dir === 'increases_risk' ? '▲' : r.dir === 'decreases_risk' ? '▼' : '•'}</span>
            <b>{r.label}</b><span>{r.text}</span>
          </li>
        ))}
      </ul>

      {late != null && (
        <p className={`actual ${run.actual.delayed ? 'late' : 'ontime'}`}>
          What really happened: {late > 0 ? `${Math.round(late)} min late` : `${Math.abs(Math.round(late))} min early`}
        </p>
      )}

      <details className="more">
        <summary>Show details</summary>
        {a.explanation && <p className="expl">{a.explanation}</p>}
        {Object.entries(run.tool_results || {}).map(([name, r]) => (
          <div key={name} className="tool">
            <b>{AGENT_NAMES[name] || name}</b> <span className={r.status === 'OK' ? 'pill ok' : 'pill warn'}>{r.status}</span>
            <p>{r.notes}</p>
            {r.records?.length > 0 && <details><summary>Raw data ({r.records.length})</summary><pre>{JSON.stringify(r.records, null, 2)}</pre></details>}
          </div>
        ))}
        <p className="meta">{run.latency_s != null ? `${run.latency_s.toFixed(1)} s` : ''} · {run.llm_calls ?? 0} Gemini calls · flight id <code>{run.flight_id}</code></p>
      </details>
    </section>
  )
}

function FlightList({ rows, onPick }) {
  return (
    <ul className="choices">
      {rows.map((f) => (
        <li key={f.flight_id}>
          <button onClick={() => onPick(f)}>
            <b>{f.sched_dep}</b> {flightName(f)} <span className="muted">{f.origin} → {f.dest} · {niceDate(f.date)}</span>
          </button>
        </li>
      ))}
    </ul>
  )
}

function Browse({ onPick }) {
  const [origin, setOrigin] = useState('DFW')
  const [dest, setDest] = useState('ORD')
  const [date, setDate] = useState('2024-11-03')
  const [rows, setRows] = useState(null)
  const [err, setErr] = useState('')
  const search = async () => {
    setErr('')
    try { setRows(await api(`/api/flights?${new URLSearchParams({ origin, dest, date, limit: 100 })}`)) } catch (e) { setErr(e.message) }
  }
  return (
    <details className="browse">
      <summary>Or browse flights</summary>
      <div className="row">
        <select value={origin} onChange={(e) => setOrigin(e.target.value)}>{AIRPORTS.map((a) => <option key={a} value={a}>{CITY[a]}</option>)}</select>
        <span>→</span>
        <select value={dest} onChange={(e) => setDest(e.target.value)}>{AIRPORTS.map((a) => <option key={a} value={a}>{CITY[a]}</option>)}</select>
        <input type="date" min="2024-01-01" max="2024-12-31" value={date} onChange={(e) => setDate(e.target.value)} />
        <button onClick={search}>Find</button>
      </div>
      {err && <p className="error">{err}</p>}
      {rows && rows.length === 0 && <p className="muted">No flights that day.</p>}
      {rows?.length > 0 && <FlightList rows={rows} onPick={onPick} />}
    </details>
  )
}

function Alerts() {
  const [q, setQ] = useState('')
  const [docs, setDocs] = useState(null)
  const [err, setErr] = useState('')
  const go = async (text = q) => {
    if (!text.trim()) return
    setErr(''); setQ(text)
    try { setDocs(await api(`/api/advisories?q=${encodeURIComponent(text)}&k=5`)) } catch (e) { setErr(e.message) }
  }
  return (
    <section className="card">
      <div className="ask">
        <input value={q} placeholder={`e.g. ${ALERT_EXAMPLE}`} onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Tab' && !q) { e.preventDefault(); setQ(ALERT_EXAMPLE) }
            else if (e.key === 'Enter') go()
          }} />
        <button className="primary" onClick={() => go()}>Search</button>
      </div>
      <div className="examples">
        {['thunderstorm Dallas Nov 3', 'fog Atlanta Nov 11', 'snow Denver November', 'turbulence Chicago'].map((x) => (
          <button key={x} className="chip" onClick={() => go(x)}>{x}</button>
        ))}
      </div>
      {err && <p className="error">{err}</p>}
      {docs && docs.length === 0 && <p className="muted">No matching alerts.</p>}
      {docs?.map((d) => (
        <div key={d.doc_id} className="doc">
          <b>{d.title}</b> <span className="pill">{words(d.classification?.category)}</span>
          <p>{plain(d.text)}</p>
        </div>
      ))}
    </section>
  )
}

export default function App() {
  const [status, setStatus] = useState(null)
  const [statusErr, setStatusErr] = useState('')
  const [tab, setTab] = useState('ask')
  const [question, setQuestion] = useState('')
  const [pinned, setPinned] = useState(null) // { q, id } from an example chip
  const [mode, setMode] = useState('fixed')
  const [busy, setBusy] = useState('')
  const [choices, setChoices] = useState(null)
  const [run, setRun] = useState(null)
  const [msg, setMsg] = useState('')
  const inputRef = useRef(null)

  useEffect(() => {
    let tries = 0
    const ping = () => api('/api/status').then(setStatus).catch((e) => {
      if (++tries < 8) setTimeout(ping, 8000); else setStatusErr(e.message)
    })
    ping()
  }, [])

  const runFlight = async (flightId, q = question) => {
    setChoices(null); setMsg(''); setRun(null); setBusy('Checking weather, alerts, traffic and history…')
    try {
      setRun(await api('/api/ask', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q || 'Will this flight arrive 15 or more minutes late, and why?', flight_id: flightId, mode }),
      }))
    } catch (e) { setMsg(e.message) } finally { setBusy('') }
  }

  const ask = async () => {
    const q = question.trim()
    if (!q) { inputRef.current?.focus(); return }
    if (pinned && pinned.q === q) return runFlight(pinned.id, q)
    if (mode === 'dynamic') return runFlight(null, q)

    setRun(null); setChoices(null)
    const p = parseQuestion(q)
    if (p.year && p.year !== 2024) { setMsg('Only 2024 flights are available.'); return }
    if (!p.date) { setMsg('Add a date, e.g. "Nov 3".'); return }
    if (!p.flightNum && !(p.origin && p.dest) && !p.carrier) {
      setMsg('Add the airline and flight number, or where you fly from and to.'); return
    }
    setMsg(''); setRun(null); setChoices(null); setBusy('Finding your flight…')
    let rows
    try {
      const qs = new URLSearchParams({ date: p.date, limit: 500 })
      if (p.origin) qs.set('origin', p.origin)
      if (p.dest) qs.set('dest', p.dest)
      if (p.carrier) qs.set('carrier', p.carrier)
      rows = await api(`/api/flights?${qs}`)
    } catch (e) { setBusy(''); setMsg(e.message); return }
    if (p.flightNum) rows = rows.filter((f) => f.flight_num === p.flightNum)
    if (p.time != null) rows = [...rows].sort((a, b) => Math.abs(toMinutes(a.sched_dep) - p.time) - Math.abs(toMinutes(b.sched_dep) - p.time))
    setBusy('')
    if (rows.length === 0) { setMsg(`No flight found on ${niceDate(p.date)}. Try another date, or browse flights below.`); return }
    const closeEnough = p.time != null && Math.abs(toMinutes(rows[0].sched_dep) - p.time) <= 60
      && (rows.length === 1 || Math.abs(toMinutes(rows[1].sched_dep) - p.time) > Math.abs(toMinutes(rows[0].sched_dep) - p.time))
    if (rows.length === 1 || closeEnough) return runFlight(rows[0].flight_id, q)
    setChoices(p.time != null ? rows.slice(0, 8) : rows.slice(0, 20))
  }

  const useExample = (ex) => { setQuestion(ex.q); setPinned({ q: ex.q, id: ex.id }); runFlight(ex.id, ex.q) }

  return (
    <div className="wrap">
      <header>
        <h1>FlightSense</h1>
        <Connection status={status} err={statusErr} />
      </header>
      <p className="sub">Will your flight be late? Ask about any 2024 flight between Atlanta, Dallas, Chicago, Denver and New York (JFK).</p>

      <nav>
        <button className={tab === 'ask' ? 'tab on' : 'tab'} onClick={() => setTab('ask')}>Ask</button>
        <button className={tab === 'alerts' ? 'tab on' : 'tab'} onClick={() => setTab('alerts')}>Weather alerts</button>
      </nav>

      {tab === 'ask' ? (
        <>
          <section className="card">
            <div className="ask">
              <input ref={inputRef} value={question} placeholder={`e.g. ${ASK_EXAMPLE}`}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Tab' && !question) { e.preventDefault(); setQuestion(ASK_EXAMPLE) }
                  else if (e.key === 'Enter' && !busy) ask()
                }} />
              <button className="primary" disabled={!!busy} onClick={ask}>Ask</button>
            </div>
            <div className="examples">
              <span className="muted">Try:</span>
              {EXAMPLES.map((ex) => <button key={ex.id} className="chip" disabled={!!busy} onClick={() => useExample(ex)}>{ex.label}</button>)}
            </div>
            {status?.gemini && (
              <div className="modes">
                {MODES.map((m) => (
                  <button key={m.key} className={mode === m.key ? 'seg on' : 'seg'} onClick={() => setMode(m.key)}>{m.label}</button>
                ))}
              </div>
            )}
            {busy && <p className="busy">{busy}</p>}
            {msg && <p className="error">{msg}</p>}
            {choices && (
              <>
                <p className="muted">Which flight?</p>
                <FlightList rows={choices} onPick={(f) => runFlight(f.flight_id)} />
              </>
            )}
            <Browse onPick={(f) => runFlight(f.flight_id, `Will ${flightName(f)} on ${niceDate(f.date)} be late?`)} />
          </section>
          {run && <Result run={run} />}
        </>
      ) : <Alerts />}
    </div>
  )
}
