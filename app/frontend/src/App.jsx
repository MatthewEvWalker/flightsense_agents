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
  const [cls, text] = status ? ['ok', 'Ready'] : err ? ['bad', "Can't reach the server"] : ['wait', 'Waking up the server (up to a minute)…']
  return (
    <span className={`conn ${cls}`} role="status" aria-live="polite">
      <span className="dot" aria-hidden="true" />Server: {text}
    </span>
  )
}

const DIR_TEXT = { increases_risk: 'Increases risk', decreases_risk: 'Decreases risk', neutral: 'Neutral' }

// Decorative spinner; the text beside it carries the meaning (and the live region announces it).
function Spinner() {
  return <span className="spinner" aria-hidden="true" />
}

// Plain-English comparison of the estimate with the average flight.
function compareLine(p, base) {
  if (p == null) return null
  const odds = p > 0 ? `about 1 in ${Math.max(2, Math.round(1 / p))} flights like this is late` : ''
  if (base == null) return odds ? `That means ${odds}.` : null
  const ratio = p / base
  const vs = ratio >= 1.3 ? `That is ${ratio.toFixed(1)}× the average flight`
    : ratio <= 0.7 ? `That is about ${ratio <= 0.55 ? 'half' : 'two-thirds'} the average flight`
    : 'That is close to the average flight'
  return `${vs} (${pct(base)} of flights are late). ${odds ? `In other words, ${odds}.` : ''}`
}

// Did the estimate line up with what happened? Written for someone who has never seen a model score.
function verdict(risk, delayed, raising) {
  const warned = risk === 'moderate' || risk === 'high'
  const signs = raising.length ? ` The warning signs were there: ${raising.join(', ')}.` : ''
  if (delayed && warned) return { cls: 'hit', icon: '✓', title: 'Right call', text: `Flagged as ${risk} risk, and it was late.` }
  if (delayed && !warned) return { cls: 'miss', icon: '✗', title: 'Missed it', text: `Rated low risk, but it was late.${signs} Low risk means less likely, not impossible.` }
  if (!delayed && warned) return { cls: 'warn', icon: '!', title: 'False alarm', text: `Rated ${risk} risk, but it arrived on time. Risk is a chance, not a promise: most ${risk}-risk flights still land on time.` }
  return { cls: 'hit', icon: '✓', title: 'Right call', text: 'Rated low risk, and it arrived on time.' }
}

// "16:54" + 54 -> "17:48" (wraps past midnight; "+1 day" when it does)
const addMinutes = (hhmm, mins) => {
  if (!hhmm || mins == null) return null
  const total = toMinutes(hhmm) + Math.round(mins)
  const day = Math.floor(total / 1440)
  const t = ((total % 1440) + 1440) % 1440
  return `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}${day > 0 ? ' (+1 day)' : day < 0 ? ' (prev. day)' : ''}`
}

const minutesText = (late) =>
  late >= 15 ? `${Math.round(late)} min late` : late > 0 ? `${Math.round(late)} min late (counts as on time)` : late === 0 ? 'exactly on time' : `${Math.abs(Math.round(late))} min early`

function Result({ run }) {
  const a = run.answer || {}
  const f = run.flight
  const late = run.actual?.arr_delay_min
  const rs = reasons(run)
  const up = rs.filter((r) => r.dir === 'increases_risk')
  const down = rs.filter((r) => r.dir === 'decreases_risk')
  const other = rs.filter((r) => r.dir !== 'increases_risk' && r.dir !== 'decreases_risk')
  const base = (run.tool_results?.historical_agent?.records || []).find((r) => r.metric === 'overall_baseline' && r.rate != null)?.rate
  const v = late != null ? verdict(a.risk, run.actual.delayed, up.map((r) => r.label)) : null

  const Rows = ({ items }) => (
    <ul className="reasons">
      {items.map((r) => (
        <li key={r.label} className={r.dir}>
          <span className="dir" aria-hidden="true">{r.dir === 'increases_risk' ? '▲' : r.dir === 'decreases_risk' ? '▼' : '•'}</span>
          <span className="sr-only">{DIR_TEXT[r.dir] || 'Neutral'}: </span>
          <b>{r.label}</b><span>{r.text}</span>
        </li>
      ))}
    </ul>
  )

  return (
    <section className="card result" aria-labelledby="result-heading" tabIndex={-1} ref={run.focusRef}>
      <h2 id="result-heading" className="sr-only">Result</h2>
      {f && <p className="flight-line">{flightName(f)} · {CITY[f.origin]} → {CITY[f.dest]} · {niceDate(f.date)} · {f.sched_dep}</p>}

      {v && (
        <p className={`verdict-banner ${v.cls}`}>
          <span className="vicon" aria-hidden="true">{v.icon}</span>
          <span><b>{v.title}.</b> {v.text}</span>
        </p>
      )}

      <div className="scoreboard">
        <div className={`tile prob risk-${a.risk || 'none'}`}>
          <div className="tile-label">FlightSense predicted</div>
          <div className="big">{pct(a.prob_delay)}</div>
          <div className="risk">{a.risk ? `${a.risk} risk` : 'no estimate'}</div>
          <div className="tile-sub">chance of arriving 15+ min late</div>
          {f && (
            <dl className="times">
              <div><dt>Scheduled departure</dt><dd>{f.sched_dep}</dd></div>
              <div><dt>Scheduled arrival</dt><dd>{f.sched_arr}</dd></div>
            </dl>
          )}
        </div>
        {late != null && (
          <>
            <div className="arrow" aria-hidden="true">→</div>
            <div className={`tile actual ${run.actual.delayed ? 'late' : 'ontime'}`}>
              <div className="tile-label">What actually happened</div>
              <div className="big">{run.actual.delayed ? 'Late' : 'On time'}</div>
              <div className="risk">{minutesText(late)}</div>
              <div className="tile-sub">{run.actual.delayed ? 'arrived 15+ min after schedule' : 'arrived within 15 min of schedule'}</div>
              {f && (
                <dl className="times">
                  <div><dt>Scheduled arrival</dt><dd>{f.sched_arr}</dd></div>
                  <div><dt>Actual arrival</dt><dd><b>{addMinutes(f.sched_arr, late)}</b></dd></div>
                </dl>
              )}
            </div>
          </>
        )}
      </div>
      {f && <p className="times-note">Times are local to each airport. Actual arrival is the scheduled time plus the recorded delay.</p>}

      <div className="estimate">
        {compareLine(a.prob_delay, base) && <p className="compare">{compareLine(a.prob_delay, base)}</p>}
        {a.recommendation && <p className="rec">{a.recommendation.replace(/^[^:]*:\s*/, '').replace(/^./, (c) => c.toUpperCase())}</p>}
        <p className="scale" aria-label="How to read the risk level">
          <span className="s-low">Low: under 20%</span><span className="s-mod">Moderate: 20–30%</span><span className="s-high">High: 30% or more</span>
        </p>
      </div>

      {run.error && <p className="error" role="alert">{run.error}</p>}

      {up.length > 0 && <div className="group up"><h3>What raises the risk</h3><Rows items={up} /></div>}
      {down.length > 0 && <div className="group down"><h3>What lowers the risk</h3><Rows items={down} /></div>}
      {other.length > 0 && <div className="group"><h3>Also checked</h3><Rows items={other} /></div>}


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
    <ul className="choices" aria-label="Matching flights">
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

function Browse({ onPick, open = false, onToggle = () => {} }) {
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
    <details className="browse" open={open} onToggle={(e) => onToggle(e.currentTarget.open)}>
      <summary>Or pick a route and day</summary>
      <div className="row">
        <label>From<select value={origin} onChange={(e) => setOrigin(e.target.value)}>{AIRPORTS.map((a) => <option key={a} value={a}>{CITY[a]}</option>)}</select></label>
        <label>To<select value={dest} onChange={(e) => setDest(e.target.value)}>{AIRPORTS.map((a) => <option key={a} value={a}>{CITY[a]}</option>)}</select></label>
        <label>Date<input type="date" min="2024-01-01" max="2024-12-31" value={date} onChange={(e) => setDate(e.target.value)} /></label>
        <button onClick={search}>Find</button>
      </div>
      {err && <p className="error" role="alert">{err}</p>}
      {rows && rows.length === 0 && <p className="muted">No flights that day.</p>}
      {rows?.length > 0 && <FlightList rows={rows} onPick={onPick} />}
    </details>
  )
}

function Alerts() {
  const [q, setQ] = useState('')
  const [docs, setDocs] = useState(null)
  const [err, setErr] = useState('')
  const [searching, setSearching] = useState(false)
  const go = async (text = q) => {
    if (!text.trim()) return
    setErr(''); setQ(text); setSearching(true)
    try { setDocs(await api(`/api/advisories?q=${encodeURIComponent(text)}&k=5`)) } catch (e) { setErr(e.message) } finally { setSearching(false) }
  }
  return (
    <section className="card" role="tabpanel" id="panel-alerts" aria-labelledby="tab-alerts">
      <div className="ask">
        <label htmlFor="alert-q" className="sr-only">Search FAA weather alerts</label>
        <input id="alert-q" value={q} placeholder={`e.g. ${ALERT_EXAMPLE}`} aria-describedby="alert-hint" onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Tab' && !q) { e.preventDefault(); setQ(ALERT_EXAMPLE) }
            else if (e.key === 'Enter') go()
          }} />
        <button className="primary" disabled={searching} onClick={() => go()}>{searching ? <Spinner /> : null}Search</button>
      </div>
      <p id="alert-hint" className="sr-only">Press Tab in the empty box to fill in the example.</p>
      <div role="status" aria-live="polite">{searching && <p className="busy"><Spinner />Searching alerts…</p>}</div>
      <div className="examples" role="group" aria-label="Example searches">
        {['thunderstorm Dallas Nov 3', 'fog Atlanta Nov 11', 'snow Denver November', 'turbulence Chicago'].map((x) => (
          <button key={x} className="chip" onClick={() => go(x)}>{x}</button>
        ))}
      </div>
      {err && <p className="error" role="alert">{err}</p>}
      <div role="status" aria-live="polite">
        {docs && docs.length === 0 && <p className="muted">No matching alerts.</p>}
        {docs?.length > 0 && <p className="sr-only">{docs.length} alerts found.</p>}
      </div>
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
  const [browseOpen, setBrowseOpen] = useState(false)
  const inputRef = useRef(null)
  const resultRef = useRef(null)
  const tabRefs = useRef({})

  // Move focus to the result when one arrives so keyboard and screen-reader users land on it.
  useEffect(() => { if (run && resultRef.current) resultRef.current.focus() }, [run])

  const TABS = [{ key: 'ask', label: 'Ask' }, { key: 'alerts', label: 'Weather alerts' }]
  const onTabKey = (e, i) => {
    const n = TABS.length
    const next = e.key === 'ArrowRight' ? (i + 1) % n : e.key === 'ArrowLeft' ? (i - 1 + n) % n : e.key === 'Home' ? 0 : e.key === 'End' ? n - 1 : null
    if (next == null) return
    e.preventDefault(); setTab(TABS[next].key); tabRefs.current[TABS[next].key]?.focus()
  }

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
    const covered = 'Atlanta, Dallas (DFW), Chicago (O\'Hare), Denver and New York (JFK)'
    if (p.elsewhere.length) {
      setMsg(`Sorry, ${p.elsewhere.join(' and ')} ${p.elsewhere.length > 1 ? 'aren\'t' : 'isn\'t'} in our data. We only have 2024 flights between ${covered}.`)
      setBrowseOpen(true); return
    }
    if (p.year && p.year !== 2024) { setMsg('Only 2024 flights are available. Try a date like "Nov 3".'); return }
    if (!p.date) { setMsg('Which day? Add a 2024 date, e.g. "Nov 3" or "11/3".'); return }
    const oneAirport = (p.origin || p.dest) && !(p.origin && p.dest)
    if (!p.flightNum && !p.carrier && !p.origin && !p.dest) {
      setMsg(`Tell me the flight: an airline and number ("United 1778"), or a route ("Dallas to Chicago"). We cover ${covered}.`)
      setBrowseOpen(true); return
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
    if (rows.length === 0) { setMsg(`No flight found on ${niceDate(p.date)}. Try another date, or browse flights below.`); setBrowseOpen(true); return }
    const closeEnough = p.time != null && Math.abs(toMinutes(rows[0].sched_dep) - p.time) <= 60
      && (rows.length === 1 || Math.abs(toMinutes(rows[1].sched_dep) - p.time) > Math.abs(toMinutes(rows[0].sched_dep) - p.time))
    if (rows.length === 1 || closeEnough) return runFlight(rows[0].flight_id, q)
    if (oneAirport && !p.flightNum && !p.carrier) {
      const where = p.origin ? `from ${CITY[p.origin]}` : `to ${CITY[p.dest]}`
      setMsg(`${rows.length} flights ${where} on ${niceDate(p.date)}. Pick one below, or add the other city, the airline or a time to narrow it down.`)
    }
    setChoices(p.time != null ? rows.slice(0, 8) : rows.slice(0, 20))
  }

  const useExample = (ex) => { setQuestion(ex.q); setPinned({ q: ex.q, id: ex.id }); runFlight(ex.id, ex.q) }

  return (
    <>
      <a href="#main" className="skip-link">Skip to main content</a>
      <main id="main" className={`wrap${run || tab === 'alerts' ? '' : ' hero'}`}>
        <header className="top">
          <h1>FlightSense</h1>
          <p className="sub">Will your flight be late? Ask about any 2024 flight between Atlanta, Dallas, Chicago, Denver and New York (JFK).</p>
          <Connection status={status} err={statusErr} />
        </header>

        <div className="tabs" role="tablist" aria-label="FlightSense sections">
          {TABS.map((t, i) => (
            <button key={t.key} role="tab" id={`tab-${t.key}`} aria-selected={tab === t.key} aria-controls={`panel-${t.key}`}
              tabIndex={tab === t.key ? 0 : -1} ref={(el) => (tabRefs.current[t.key] = el)}
              className={tab === t.key ? 'tab on' : 'tab'} onClick={() => setTab(t.key)} onKeyDown={(e) => onTabKey(e, i)}>{t.label}</button>
          ))}
        </div>

        {tab === 'ask' ? (
          <>
            <section className="card" role="tabpanel" id="panel-ask" aria-labelledby="tab-ask">
              <div className="ask">
                <label htmlFor="ask-q" className="sr-only">Your flight question</label>
                <input id="ask-q" ref={inputRef} value={question} placeholder={`e.g. ${ASK_EXAMPLE}`} aria-describedby="ask-hint"
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Tab' && !question) { e.preventDefault(); setQuestion(ASK_EXAMPLE) }
                    else if (e.key === 'Enter' && !busy) ask()
                  }} />
                <button className="primary" disabled={!!busy} onClick={ask}>{busy ? <Spinner /> : null}Ask</button>
              </div>
              <p id="ask-hint" className="hint">
                Say the flight and the day: <b>airline + number</b> ("Delta 356 on Dec 16") or <b>city to city</b> ("Denver to New York, Nov 27").
                Atlanta, Dallas, Chicago, Denver and New York (JFK) only, 2024.<span className="sr-only"> Press Tab in the empty box to fill in the example.</span>
              </p>
              <div className="examples" role="group" aria-label="Example flights">
                <span className="muted">Try:</span>
                {EXAMPLES.map((ex) => <button key={ex.id} className="chip" disabled={!!busy} onClick={() => useExample(ex)}>{ex.label}</button>)}
              </div>
              {status?.gemini && (
                <div className="modes" role="group" aria-label="Answer mode">
                  {MODES.map((m) => (
                    <button key={m.key} className={mode === m.key ? 'seg on' : 'seg'} aria-pressed={mode === m.key} onClick={() => setMode(m.key)}>{m.label}</button>
                  ))}
                </div>
              )}
              <div role="status" aria-live="polite">
                {busy && <p className="busy"><Spinner />{busy}</p>}
              </div>
              {msg && <p className={choices ? 'note' : 'error'} role={choices ? 'status' : 'alert'}>{msg}</p>}
              {choices && (
                <>
                  {!msg && <p className="muted" id="which-flight">Which flight?</p>}
                  <FlightList rows={choices} onPick={(f) => runFlight(f.flight_id)} />
                </>
              )}
              <Browse open={browseOpen} onToggle={setBrowseOpen} onPick={(f) => runFlight(f.flight_id, `Will ${flightName(f)} on ${niceDate(f.date)} be late?`)} />
            </section>
            {run && <Result run={{ ...run, focusRef: resultRef }} />}
          </>
        ) : <Alerts />}
      </main>
    </>
  )
}
