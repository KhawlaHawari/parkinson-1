import clsx from 'clsx'
import { Download, FileUp, Loader2, X } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { ModelTag, Panel, RoutingTable } from '../components/forecast'
import { ErrorBox, Loading } from '../components/ui'
import { postJSON, shortModel, useApi, type Route } from '../lib/api'

type Schema = { routes: Route[]; columns: string[] }
type Out = {
  patient_id: string; visits: number; situation: string; np3_now: number
  pred_12m: number; low_12m: number | null; high_12m: number | null; model_12m: string
  pred_24m: number; low_24m: number | null; high_24m: number | null; model_24m: string; band_24m: string | null
  prob_rapid: number; model_rapid: string
}
type Batch = { results: Out[]; errors: { patient_id: string; error: string }[] }
type SortKey = 'patient_id' | 'np3_now' | 'pred_12m' | 'pred_24m' | 'prob_rapid'

/** small RFC-4180-ish parser: quotes, escaped quotes, comma or semicolon delimiters */
function parseCSV(text: string): Record<string, string>[] {
  const first = text.split(/\r?\n/, 1)[0] ?? ''
  const delim = (first.match(/;/g)?.length ?? 0) > (first.match(/,/g)?.length ?? 0) ? ';' : ','
  const rows: string[][] = []
  let row: string[] = [], cell = '', q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++ } else if (c === '"') q = false; else cell += c
    } else if (c === '"') q = true
    else if (c === delim) { row.push(cell); cell = '' }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(cell); rows.push(row); row = []; cell = ''
    } else cell += c
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row) }
  const [head, ...body] = rows.filter((r) => r.some((x) => x.trim() !== ''))
  if (!head) return []
  const keys = head.map((h) => h.trim())
  return body.map((r) => Object.fromEntries(keys.map((k, i) => [k, (r[i] ?? '').trim()])))
}

const toCSV = (rows: Record<string, unknown>[]) => {
  if (!rows.length) return ''
  const keys = Object.keys(rows[0])
  const esc = (v: unknown) => { const s = v === null || v === undefined ? '' : typeof v === 'number' ? String(Math.round(v * 100) / 100) : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s }
  return [keys.join(','), ...rows.map((r) => keys.map((k) => esc(r[k])).join(','))].join('\n')
}
const download = (name: string, text: string) => {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  a.download = name
  a.click()
  URL.revokeObjectURL(a.href)
}

export default function MultiplePatients() {
  const { data: schema, error, loading } = useApi<Schema>('/api/predict/schema')
  const [file, setFile] = useState<{ name: string; rows: Record<string, string>[] } | null>(null)
  const [res, setRes] = useState<Batch | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [drag, setDrag] = useState(false)
  const [sort, setSort] = useState<{ k: SortKey; dir: 1 | -1 }>({ k: 'prob_rapid', dir: -1 })
  const input = useRef<HTMLInputElement>(null)

  const unknownCols = useMemo(() => {
    if (!file || !schema) return []
    return Object.keys(file.rows[0] ?? {}).filter((k) => !schema.columns.includes(k))
  }, [file, schema])

  const read = async (f: File) => {
    setErr(null); setRes(null)
    const rows = parseCSV(await f.text())
    if (!rows.length) { setErr('No rows found in that file.'); return }
    if (!('NP3TOT' in rows[0])) { setErr('The file needs an NP3TOT column (MDS-UPDRS III). Download the template to see the format.'); return }
    setFile({ name: f.name, rows })
  }

  const run = async () => {
    if (!file) return
    setBusy(true); setErr(null)
    try { setRes(await postJSON<Batch>('/api/predict/batch', { rows: file.rows })) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  const template = () => {
    if (!schema) return
    const ex: Record<string, string>[] = [
      { patient_id: 'P001', visit_month: '0', NP3TOT: '22', np2_total: '8', age_at_visit: '63', is_male: '1', nhy_stage: '2', moca_total: '27' },
      { patient_id: 'P001', visit_month: '12', NP3TOT: '27', np2_total: '10', age_at_visit: '64', is_male: '1', nhy_stage: '2', moca_total: '26' },
      { patient_id: 'P002', visit_month: '0', NP3TOT: '35', age_at_visit: '71', is_male: '0', nhy_stage: '3', datscan_putamen_sbr: '0.6' },
    ]
    download('neurotrace_template.csv', toCSV(ex.map((r) => Object.fromEntries(schema.columns.map((c) => [c, r[c] ?? ''])))))
  }

  const sorted = useMemo(() => {
    const r = [...(res?.results ?? [])]
    return r.sort((a, b) => {
      const x = a[sort.k], y = b[sort.k]
      return (typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true })) * sort.dir
    })
  }, [res, sort])

  const stats = useMemo(() => {
    const r = res?.results ?? []
    if (!r.length) return null
    const mean = (f: (o: Out) => number) => r.reduce((s, o) => s + f(o), 0) / r.length
    return {
      n: r.length, hist: r.filter((o) => o.situation === 'history').length,
      d12: mean((o) => o.pred_12m - o.np3_now), d24: mean((o) => o.pred_24m - o.np3_now),
      risky: r.filter((o) => o.prob_rapid >= 0.5).length,
    }
  }, [res])

  if (error) return <ErrorBox message={error} />
  if (loading || !schema) return <Loading />

  const th = (k: SortKey, label: string) => (
    <th className="cursor-pointer select-none px-3 py-2.5 font-normal hover:text-ink" onClick={() => setSort((s) => ({ k, dir: s.k === k ? (s.dir === 1 ? -1 : 1) : -1 }))}>
      {label}{sort.k === k && (sort.dir === 1 ? ' ↑' : ' ↓')}
    </th>
  )

  return (
    <div>
      <h1 className="rise-in text-[clamp(28px,3.2vw,40px)] font-light tracking-[-0.02em] text-ink">Predict a cohort</h1>
      <p className="mt-2 max-w-2xl text-[14px] text-muted">
        Upload one row per visit. Rows sharing a <code className="font-mono text-ink">patient_id</code> form that patient&rsquo;s history (ordered by <code className="font-mono text-ink">visit_month</code>),
        which hands the 24-month forecast to the history-trained model where it wins.
      </p>

      <div className="mt-7 grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Panel>
          <div
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) read(f) }}
            onClick={() => input.current?.click()}
            className={clsx('grid cursor-pointer place-items-center rounded-xl border border-dashed px-6 py-10 text-center transition-colors',
              drag ? 'border-brand bg-brand-soft' : 'border-line hover:border-brand/50')}>
            <FileUp className="h-7 w-7 text-brand" />
            <div className="mt-3 text-[14px] text-ink">{file ? file.name : 'Drop a CSV here or click to choose'}</div>
            <div className="mt-1 text-[12px] text-muted">{file ? `${file.rows.length} rows · ${new Set(file.rows.map((r) => r.patient_id || Math.random())).size} patients` : 'Comma or semicolon separated · NP3TOT required'}</div>
            <input ref={input} type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) read(f); e.target.value = '' }} />
          </div>
          {unknownCols.length > 0 && <p className="mt-3 text-[12px] text-warn">Ignored columns: {unknownCols.join(', ')}</p>}
          {err && <div className="mt-3 rounded-lg border border-danger/40 bg-danger-soft px-3 py-2 text-[12.5px] text-danger">{err}</div>}
          <div className="mt-5 flex flex-wrap gap-2">
            <button onClick={run} disabled={!file || busy} className="btn-light">{busy && <Loader2 className="h-4 w-4 animate-spin" />}{busy ? 'Running…' : 'Predict all'}</button>
            <button onClick={template} className="btn-ghost"><Download className="h-4 w-4" /> Template</button>
            {file && <button onClick={() => { setFile(null); setRes(null) }} className="btn-ghost text-muted"><X className="h-4 w-4" /> Remove</button>}
          </div>
        </Panel>
        <Panel title="One model per prediction" sub="Lowest held-out error for each question and input">
          <RoutingTable routes={schema.routes} />
        </Panel>
      </div>

      {res && (
        <div className="mt-6 space-y-5">
          {stats && (
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
              {[[String(stats.n), 'patients forecast'], [String(stats.hist), 'with visit history'],
                [`${stats.d24 >= 0 ? '+' : ''}${stats.d24.toFixed(1)}`, 'mean change at 24 m'], [String(stats.risky), 'risk of worsening ≥ 50%']].map(([v, l]) => (
                <div key={l} className="glass rounded-2xl border border-line p-4">
                  <div className="text-[28px] font-light text-ink tabular">{v}</div>
                  <div className="eyebrow mt-1">{l}</div>
                </div>
              ))}
            </div>
          )}
          <Panel title="Results" sub="Click a column to sort. Ranges are 95% predictive intervals."
            action={<button onClick={() => download('neurotrace_predictions.csv', toCSV(res.results))} className="btn-ghost"><Download className="h-4 w-4" /> CSV</button>}>
            <div className="scroll-thin -mx-5 overflow-x-auto">
              <table className="w-full min-w-[860px] text-[13px]">
                <thead><tr className="border-b border-line text-left text-[12px] text-muted">
                  {th('patient_id', 'Patient')}<th className="px-3 py-2.5 font-normal">Visits</th>{th('np3_now', 'UPDRS III now')}
                  {th('pred_12m', '+12 m')}{th('pred_24m', '+24 m')}<th className="px-3 py-2.5 font-normal">24 m band</th>{th('prob_rapid', 'Risk ≥ 3.5 pts')}
                </tr></thead>
                <tbody className="tabular">
                  {sorted.map((o) => (
                    <tr key={o.patient_id} className="border-b border-line/60 last:border-0 hover:bg-white/[0.02]">
                      <td className="px-3 py-2.5 text-ink">{o.patient_id}</td>
                      <td className="px-3 py-2.5 text-muted">{o.visits}</td>
                      <td className="px-3 py-2.5">{o.np3_now.toFixed(0)}</td>
                      <td className="px-3 py-2.5"><b className="font-medium text-ink">{o.pred_12m.toFixed(1)}</b> <span className="text-[11px] text-muted">{o.low_12m?.toFixed(0)}–{o.high_12m?.toFixed(0)}</span><div className="font-mono text-[10px] text-muted">{shortModel(o.model_12m)}</div></td>
                      <td className="px-3 py-2.5"><b className="font-medium text-ink">{o.pred_24m.toFixed(1)}</b> <span className="text-[11px] text-muted">{o.low_24m?.toFixed(0)}–{o.high_24m?.toFixed(0)}</span><div className={clsx('font-mono text-[10px]', o.situation === 'history' ? 'text-brand' : 'text-muted')}>{shortModel(o.model_24m)}</div></td>
                      <td className="px-3 py-2.5 text-muted">{o.band_24m}</td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 rounded-full bg-white/[0.05]"><div className="h-full rounded-full" style={{ width: `${o.prob_rapid * 100}%`, background: o.prob_rapid >= 0.5 ? 'var(--danger)' : 'var(--ok)' }} /></div>
                          <span>{Math.round(o.prob_rapid * 100)}%</span>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {res.errors.length > 0 && (
              <div className="mt-4 rounded-lg border border-warn/30 bg-warn-soft p-3 text-[12.5px] text-ink">
                <b>{res.errors.length} patient{res.errors.length > 1 ? 's' : ''} skipped:</b>
                <ul className="mt-1 list-disc pl-5 text-muted">{res.errors.slice(0, 8).map((e) => <li key={e.patient_id}>{e.patient_id}: {e.error}</li>)}</ul>
              </div>
            )}
            <div className="mt-4 flex flex-wrap gap-2"><ModelTag label="rapid-worsening risk" metric={shortModel(res.results[0]?.model_rapid ?? '')} /></div>
          </Panel>
        </div>
      )}
    </div>
  )
}
