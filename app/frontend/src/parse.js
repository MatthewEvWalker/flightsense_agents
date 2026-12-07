// Reads a plain-English flight question without an LLM: airline, flight number, airports, date, time.
// Only 2024 flights between these five airports exist in the data.

export const CITY = { ATL: 'Atlanta', DFW: 'Dallas', ORD: 'Chicago', DEN: 'Denver', JFK: 'New York' }

const AIRPORT_WORDS = [
  ['ATL', /\b(atlanta|atl)\b/gi],
  ['DFW', /\b(dallas(?:[\s-]+fort\s+worth)?|fort\s+worth|dfw)\b/gi],
  ['ORD', /\b(chicago|o'?hare|ord)\b/gi],
  ['DEN', /\b(denver|den)\b/gi],
  ['JFK', /\b(new\s+york(?:\s+city)?|nyc|jfk|kennedy)\b/gi],
]

const AIRLINE_NAMES = [
  ['UA', 'united'], ['AA', 'american'], ['DL', 'delta'], ['F9', 'frontier'],
  ['B6', 'jet\\s?blue'], ['WN', 'southwest'], ['NK', 'spirit'], ['OO', 'skywest'],
  ['MQ', 'envoy'], ['YX', 'republic'],
]
const CODES = 'AA|B6|DL|F9|MQ|NK|OO|UA|WN|YX'

const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
const MONTH_RE = '(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\\.?'

const pad = (n) => String(n).padStart(2, '0')

function findAirports(text) {
  const hits = []
  for (const [code, re] of AIRPORT_WORDS) {
    for (const m of text.matchAll(re)) hits.push({ code, index: m.index })
  }
  hits.sort((a, b) => a.index - b.index)
  const seen = new Set()
  const uniq = hits.filter((h) => !seen.has(h.code) && seen.add(h.code))
  let origin = null
  let dest = null
  for (const h of uniq) {
    const before = text.slice(Math.max(0, h.index - 9), h.index).toLowerCase()
    if (/\b(from|out of|leaving|departing)\s*$/.test(before)) origin = origin || h.code
    else if (/\b(to|into|arriving|landing)\s*(in|at)?\s*$/.test(before)) dest = dest || h.code
  }
  for (const h of uniq) {
    if (h.code === origin || h.code === dest) continue
    if (!origin) origin = h.code
    else if (!dest) dest = h.code
  }
  return { origin, dest }
}

function findAirline(text) {
  let m = text.match(new RegExp(`\\b(${CODES})\\s?-?(\\d{1,4})\\b`, 'i'))
  if (m) return { carrier: m[1].toUpperCase(), flightNum: Number(m[2]) }
  for (const [code, name] of AIRLINE_NAMES) {
    m = text.match(new RegExp(`\\b${name}(?:\\s+air\\s?lines?|\\s+airways)?(?:\\s+flight)?\\s*#?\\s*(\\d{1,4})?\\b`, 'i'))
    if (m) return { carrier: code, flightNum: m[1] ? Number(m[1]) : null }
  }
  m = text.match(new RegExp(`\\b(${CODES})\\b`))
  const num = text.match(/\bflight\s*#?\s*(\d{1,4})\b/i)
  return { carrier: m ? m[1] : null, flightNum: num ? Number(num[1]) : null }
}

function findDate(text) {
  let m = text.match(/\b(20\d\d)-(\d{1,2})-(\d{1,2})\b/)
  if (m) return { date: `${m[1]}-${pad(m[2])}-${pad(m[3])}`, year: Number(m[1]) }
  m = text.match(new RegExp(`\\b${MONTH_RE}\\s+(\\d{1,2})(?:st|nd|rd|th)?(?:,?\\s+(20\\d\\d))?\\b`, 'i'))
  if (!m) {
    const r = text.match(new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?${MONTH_RE}(?:,?\\s+(20\\d\\d))?\\b`, 'i'))
    if (r) m = [r[0], r[2], r[1], r[3]]
  }
  if (m) {
    const month = MONTHS.indexOf(m[1].slice(0, 3).toLowerCase()) + 1
    const year = m[3] ? Number(m[3]) : 2024
    return { date: `2024-${pad(month)}-${pad(m[2])}`, year }
  }
  m = text.match(/\b(\d{1,2})\/(\d{1,2})(?:\/(\d{2,4}))?\b/)
  if (m) {
    const y = m[3] ? Number(m[3].length === 2 ? `20${m[3]}` : m[3]) : 2024
    return { date: `2024-${pad(m[1])}-${pad(m[2])}`, year: y }
  }
  return { date: null, year: null }
}

function findTime(text) {
  let m = text.match(/\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?=\s|$|[,.?!])/i)
  if (m) {
    let h = Number(m[1]) % 12
    if (/p/i.test(m[3])) h += 12
    return h * 60 + Number(m[2] || 0)
  }
  m = text.match(/\b(\d{1,2}):(\d{2})\b/)
  if (m) return Number(m[1]) * 60 + Number(m[2])
  if (/\bmorning\b/i.test(text)) return 9 * 60
  if (/\bafternoon\b/i.test(text)) return 15 * 60
  if (/\bevening|tonight\b/i.test(text)) return 19 * 60
  return null
}

export function parseQuestion(text) {
  return { ...findAirports(text), ...findAirline(text), ...findDate(text), time: findTime(text) }
}

export const toMinutes = (hhmm) => {
  const [h, m] = (hhmm || '0:0').split(':').map(Number)
  return h * 60 + m
}
