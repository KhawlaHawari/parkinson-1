import clsx from 'clsx'
import { ChevronDown, Dice5, Eraser, Loader2, Printer } from 'lucide-react'
import { useMemo, useState, type FormEvent } from 'react'
import { BandPill, BigNumber, Drivers, ForecastChart, Panel, RoutingTable } from '../components/forecast'
import { ErrorBox, Loading } from '../components/ui'
import { getJSON, postJSON, useApi, type Driver, type Route, type Routed } from '../lib/api'

type Field = {
  key: string; label: string; unit: string | null; min: number; max: number; step: number; required: boolean
  help?: string; choices?: { label: string; value: number }[]
}
type Schema = { groups: { name: string; fields: Field[] }[]; routes: Route[]; columns: string[] }
type Similar = {
  k: number; rapid_rate: number | null; avg_rate: number | null; median_change_12m: number | null; matched_on: string[]
  patients: { np3_now: number | null; np3_12m: number | null; np3_24m: number | null; age: number | null; nhy: number | null; rapid: number | null }[]
}
type Result = Routed & { base_value: number; drivers: Driver[]; similar: Similar; completeness: { filled: number; total: number } }
type Example = { patno: number; actual: { np3_12m: number | null; np3_24m: number | null } }

function FieldInput({ f, value, onChange }: { f: Field; value: string; onChange: (v: string) => void }) {
  const out = value !== '' && (Number(value) < f.min || Number(value) > f.max)
  return (
    <label className="block">
      <div className="mb-1.5 text-[12px] text-muted">
        {f.label}{f.required && <span className="text-brand"> *</span>}
        {f.unit && !f.choices && <span className="ml-1 text-muted/60">({f.unit})</span>}
      </div>
      {f.choices ? (
        <select className="field" value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">Not given</option>
          {f.choices.map((c) => <option key={c.label} value={String(c.value)}>{c.label}</option>)}
        </select>
      ) : (
        <input type="number" inputMode="decimal" step={f.step} min={f.min} max={f.max} value={value}
          placeholder={f.required ? 'required' : 'Not measured'} onChange={(e) => onChange(e.target.value)}
          className={clsx('field tabular', out && 'border-danger')} />
      )}
    </label>
  )
}

function SimilarBox({ s }: { s: Similar }) {
  const pct = s.rapid_rate === null ? null : Math.round(s.rapid_rate * 100)
  const avg = s.avg_rate === null ? null : Math.round(s.avg_rate * 100)
  const higher = pct !== null && avg !== null && pct > avg
  return (
    <div className="rounded-xl border border-line bg-white/[0.02] p-4">
      <div className="eyebrow">Similar patients · worsening ≥ 3.5 pts in 12 months</div>
      <div className="mt-2 flex items-center gap-3">
        <span className="text-[34px] font-light leading-none text-ink tabular">{pct === null ? '—' : `${pct}%`}</span>
        {avg !== null && pct !== null && (
          <span className={clsx('rounded-md px-2 py-0.5 font-mono text-[11px]', higher ? 'bg-danger-soft text-danger' : 'bg-ok-soft text-ok')}>
            {higher ? 'Higher' : pct === avg ? 'Same as' : 'Lower'} than average {avg}%
          </span>
        )}
      </div>
      <p className="mt-2 text-[12.5px] leading-relaxed text-muted">
        Among the {s.k} PPMI Parkinson&rsquo;s patients most similar to this profile (matched on {s.matched_on.join(', ').toLowerCase()}),
        {' '}{pct ?? '—'}% worsened by at least 3.5 MDS-UPDRS III points within 12 months
        {s.median_change_12m !== null && <> (median change {s.median_change_12m >= 0 ? '+' : ''}{s.median_change_12m.toFixed(1)} pts)</>}.
        This is an observed rate, not an individual prediction.
      </p>
    </div>
  )
}

export default function SinglePatient() {
  const { data: schema, error, loading } = useApi<Schema>('/api/predict/schema')
  const [values, setValues] = useState<Record<string, string>>({})
  const [more, setMore] = useState(false)
  const [example, setExample] = useState<Example | null>(null)
  const [res, setRes] = useState<Result | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const key = useMemo(() => schema?.groups.find((g) => g.name === 'Key')?.fields ?? [], [schema])
  const extra = useMemo(() => schema?.groups.filter((g) => g.name !== 'Key') ?? [], [schema])
  const extraFilled = extra.flatMap((g) => g.fields).filter((f) => (values[f.key] ?? '') !== '').length
  const set = (k: string, v: string) => { setValues((s) => ({ ...s, [k]: v })); setExample(null) }

  const loadExample = async () => {
    setErr(null)
    try {
      const e = await getJSON<{ patno: number; values: Record<string, number | null> } & Example>('/api/predict/example')
      setValues(Object.fromEntries(Object.entries(e.values).map(([k, v]) => [k, v === null ? '' : String(v)])))
      setExample({ patno: e.patno, actual: e.actual })
      setRes(null)
    } catch (e) { setErr((e as Error).message) }
  }

  const submit = async (ev?: FormEvent) => {
    ev?.preventDefault()
    if ((values.NP3TOT ?? '') === '') { setErr('MDS-UPDRS III is required.'); return }
    setBusy(true); setErr(null)
    try {
      const body: Record<string, number | null> = {}
      for (const [k, v] of Object.entries(values)) body[k] = v === '' ? null : Number(v)
      setRes(await postJSON<Result>('/api/predict', body))
      if (window.innerWidth < 1024) setTimeout(() => document.getElementById('result')?.scrollIntoView({ behavior: 'smooth' }), 50)
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  if (error) return <ErrorBox message={error} />
  if (loading || !schema) return <Loading label="Loading model…" />

  return (
    <div>
      <h1 className="rise-in text-[clamp(28px,3.2vw,40px)] font-light tracking-[-0.02em] text-ink">Predict one patient&rsquo;s progression</h1>

      <div className="mt-7 grid items-start gap-5 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.25fr)]">
        {/* ---------------- form */}
        <form onSubmit={submit} noValidate className="no-print glass rounded-2xl border border-line p-5">
          <p className="text-[13px] leading-relaxed text-muted">
            Only MDS-UPDRS III is required. Leave anything you haven&rsquo;t measured empty: the model was trained on PPMI visits where
            most measurements are missing and handles the gaps itself.
          </p>
          {example && (
            <p className="mt-3 rounded-lg bg-brand-soft px-3 py-2 text-[12.5px] text-ink">
              Filled with held-out PPMI patient <b>#{example.patno}</b>, never seen in training. Their real outcome appears next to the forecast.
            </p>
          )}
          <div className="mt-5 grid grid-cols-2 gap-x-3 gap-y-4">
            {key.map((f) => <FieldInput key={f.key} f={f} value={values[f.key] ?? ''} onChange={(v) => set(f.key, v)} />)}
          </div>

          <button type="button" onClick={() => setMore(!more)} className="mt-5 flex w-full items-center justify-between border-t border-line pt-4 text-left text-[13px] text-muted hover:text-ink">
            <span>More measurements {extraFilled > 0 && <span className="text-brand">· {extraFilled} filled</span>}</span>
            <ChevronDown className={clsx('h-4 w-4 transition-transform', more && 'rotate-180')} />
          </button>
          {more && extra.map((g) => (
            <div key={g.name} className="mt-4">
              <div className="eyebrow mb-2.5">{g.name}</div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-4">
                {g.fields.map((f) => <FieldInput key={f.key} f={f} value={values[f.key] ?? ''} onChange={(v) => set(f.key, v)} />)}
              </div>
            </div>
          ))}

          {err && <div className="mt-4 rounded-lg border border-danger/40 bg-danger-soft px-3 py-2 text-[12.5px] text-danger">{err}</div>}
          <div className="mt-6 flex flex-wrap items-center gap-2">
            <button type="submit" disabled={busy} className="btn-light">
              {busy && <Loader2 className="h-4 w-4 animate-spin" />}{busy ? 'Running…' : 'Predict progression'}
            </button>
            <button type="button" onClick={loadExample} className="btn-ghost"><Dice5 className="h-4 w-4" /> Example patient</button>
            <button type="button" onClick={() => { setValues({}); setRes(null); setExample(null); setErr(null) }} className="btn-ghost text-muted"><Eraser className="h-4 w-4" /> Clear</button>
          </div>
        </form>

        {/* ---------------- result */}
        <div id="result" className="print-area">
          {!res ? (
            <Panel>
              <div className="py-6">
                <div className="eyebrow">Which model answers what</div>
                <p className="mt-2 max-w-lg text-[13.5px] leading-relaxed text-muted">
                  Each forecast comes from the model with the lowest error on 583 held-out PPMI patients <i>for that question</i>.
                  A form gives a single visit, so the left column applies; the doctor portal and multi-visit uploads use the right one.
                </p>
                <div className="mt-5"><RoutingTable routes={schema.routes} highlight="single_visit" /></div>
              </div>
            </Panel>
          ) : (
            <Panel>
              <div className="hidden print:block print:mb-4">
                <h1 className="text-xl">NeuroTrace — progression forecast</h1>
                <p className="text-sm">{new Date().toLocaleString()} · research prototype, not for clinical use</p>
              </div>
              <div className="flex flex-wrap items-start gap-x-12 gap-y-5">
                <BigNumber title="MDS-UPDRS III in 12 months" h={res.h12} actual={example?.actual.np3_12m} />
                <BigNumber title="In 24 months" h={res.h24} actual={example?.actual.np3_24m} />
                <div className="ml-auto flex flex-col items-end gap-2">
                  <BandPill band={res.h24.band} suffix=" at 24 m" />
                  <button onClick={() => window.print()} className="no-print inline-flex items-center gap-1.5 text-[12px] text-muted hover:text-ink"><Printer className="h-3.5 w-3.5" /> Print</button>
                </div>
              </div>

              <div className="mt-6"><ForecastChart f={res} actual={example?.actual} /></div>
              <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
                Today {res.current.np3.toFixed(0)} pts. Shaded band: 95% predictive interval (± 1.96 × the model&rsquo;s test RMSE).
                Severity bands: mild ≤ 32, moderate 33–58, severe ≥ 59.
              </p>

              <div className="mt-6 grid gap-4 xl:grid-cols-[minmax(0,1fr)_200px]">
                <SimilarBox s={res.similar} />
                <div className="rounded-xl border border-line bg-white/[0.02] p-4">
                  <div className="eyebrow">Model risk · 12 m</div>
                  <div className="mt-2 text-[34px] font-light leading-none text-ink tabular">{Math.round(res.rapid.prob * 100)}%</div>
                  <p className="mt-2 text-[11.5px] leading-relaxed text-muted">P(worsening ≥ 3.5 pts). {res.rapid.label.replace('Tabular ', '')} classifier, AUC {res.rapid.auc?.toFixed(2)}: a tendency, not a verdict.</p>
                </div>
              </div>

              <div className="mt-7">
                <h3 className="text-[14px] font-medium text-ink">What drives this forecast</h3>
                <p className="mb-3 mt-0.5 text-[12px] text-muted">TreeSHAP contribution to the 12-month value, in points, from the cohort average of {res.base_value.toFixed(1)}.</p>
                <Drivers drivers={res.drivers} note={<>≈ = not entered; the model used its learned default for a missing value. {res.completeness.filled}/{res.completeness.total} fields provided.</>} />
              </div>

              <p className="mt-6 border-t border-line pt-4 font-mono text-[10.5px] leading-relaxed text-muted">
                +12 m: {res.h12.label} (MAE {res.h12.mae?.toFixed(2)}) · +24 m: {res.h24.label} (MAE {res.h24.mae?.toFixed(2)}) · risk: {res.rapid.label} classifier (AUC {res.rapid.auc?.toFixed(2)}).
                Scores on 583 held-out PPMI patients. Research tool, not a medical device.
              </p>
            </Panel>
          )}
        </div>
      </div>
    </div>
  )
}
