import clsx from 'clsx'
import { AlertTriangle, CheckCircle2, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { BandPill, BigNumber, Drivers, ForecastChart, ModelTag, Panel } from '../components/forecast'
import { ErrorBox, Loading } from '../components/ui'
import { fmt, useApi, type PatientDetail, type PatientRow } from '../lib/api'

type Filter = 'pd' | 'all' | 'rapid' | 'stable' | 'history'
const FILTERS: { v: Filter; label: string }[] = [
  { v: 'pd', label: "Parkinson's" }, { v: 'all', label: 'All' }, { v: 'rapid', label: 'Worsened' },
  { v: 'stable', label: 'Stable' }, { v: 'history', label: '≥ 4 visits' },
]

function PatientList({ rows, selected, onSelect }: { rows: PatientRow[]; selected?: number; onSelect: (p: number) => void }) {
  const [q, setQ] = useState('')
  const [f, setF] = useState<Filter>('pd')
  const list = useMemo(() => rows.filter((r) => {
    if (q && !String(r.patno).includes(q.trim())) return false
    if (f === 'pd') return r.cohort === "Parkinson's Disease"
    if (f === 'rapid') return r.rapid === 1
    if (f === 'stable') return r.rapid === 0
    if (f === 'history') return (r.visits ?? 0) >= 4
    return true
  }), [rows, f, q])

  return (
    <div className="glass flex h-full flex-col overflow-hidden rounded-2xl border border-line">
      <div className="space-y-3 border-b border-line p-4">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Patient ID…" inputMode="numeric" className="field" style={{ paddingLeft: 36 }} />
        </div>
        <div className="flex flex-wrap gap-1.5">
          {FILTERS.map((o) => (
            <button key={o.v} onClick={() => setF(o.v)} className={clsx('rounded-full px-2.5 py-1 text-[11.5px] transition-colors',
              f === o.v ? 'bg-[#eef2f8] text-[#05070c]' : 'bg-white/[0.04] text-muted hover:text-ink')}>{o.label}</button>
          ))}
        </div>
        <div className="eyebrow">{list.length} of {rows.length} held-out patients</div>
      </div>
      <ul className="scroll-thin max-h-[300px] flex-1 overflow-y-auto p-2 lg:max-h-none">
        {list.map((r) => (
          <li key={r.patno}>
            <button onClick={() => onSelect(r.patno)} className={clsx('flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left transition-colors',
              selected === r.patno ? 'bg-brand-soft' : 'hover:bg-white/[0.03]')}>
              <span className={clsx('h-1.5 w-1.5 shrink-0 rounded-full', r.rapid === 1 ? 'bg-danger' : r.rapid === 0 ? 'bg-ok' : 'bg-muted')} />
              <div className="min-w-0 flex-1">
                <div className={clsx('text-[13.5px] tabular', selected === r.patno ? 'text-brand' : 'text-ink')}>#{r.patno}</div>
                <div className="text-[11.5px] text-muted">{fmt(r.age, 0)} y · {r.male === 1 ? 'M' : r.male === 0 ? 'F' : '—'} · H&amp;Y {fmt(r.nhy, 0)} · {r.visits} visits</div>
              </div>
              <div className="text-right font-mono text-[12px] text-ink tabular">{fmt(r.np3, 0)}</div>
            </button>
          </li>
        ))}
        {!list.length && <li className="p-6 text-center text-[13px] text-muted">No patients match.</li>}
      </ul>
    </div>
  )
}

function Detail({ patno }: { patno: number }) {
  const { data: d, error, loading } = useApi<PatientDetail>(`/api/patients/${patno}`)
  if (loading && !d) return <Loading label={`Forecasting patient #${patno}…`} />
  if (error) return <ErrorBox message={error} />
  if (!d) return null

  const p = d.profile
  const f = d.forecast
  const m0 = d.visits.at(-1)?.elapsed_months_bl ?? 0
  const history = d.visits.filter((v) => v.NP3TOT !== null).map((v) => ({ month: Math.round(((v.elapsed_months_bl ?? 0) - m0) * 10) / 10, np3: v.NP3TOT, attention: v.attention }))
  const high = f.rapid.prob >= 0.5
  const maxA = Math.max(1e-9, ...d.visits.map((v) => v.attention ?? 0))

  return (
    <div className="space-y-5">
      <Panel>
        <div className="flex flex-wrap items-start justify-between gap-5">
          <div>
            <div className="eyebrow">{String(p.COHORT_DEFINITION ?? '')} · latest visit {p.visit_date ?? '—'} · {d.visits.length} visits</div>
            <h1 className="mt-2 text-[30px] font-light tracking-tight text-ink">Patient #{patno}</h1>
            <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[12.5px] text-muted">
              <span>{fmt(p.age_at_visit as number, 0)} years · {p.is_male === 1 ? 'male' : p.is_male === 0 ? 'female' : 'sex n/a'}</span>
              <span>H&amp;Y {fmt(p.nhy_stage as number, 0)}</span>
              <span>LEDD {fmt(p.ledd as number, 0)} mg</span>
              <span>{p.pd_state_on === 1 ? 'examined ON' : 'examined OFF / untreated'}</span>
              <span>putamen SBR {fmt(p.datscan_putamen_sbr as number, 2)}</span>
            </div>
          </div>
          <div className={clsx('flex items-center gap-3 rounded-xl px-4 py-3', high ? 'bg-danger-soft' : 'bg-ok-soft')}>
            {high ? <AlertTriangle className="h-5 w-5 text-danger" /> : <CheckCircle2 className="h-5 w-5 text-ok" />}
            <div>
              <div className={clsx('text-[13px] font-medium', high ? 'text-danger' : 'text-ok')}>{high ? 'Higher risk of rapid worsening' : 'Slow course expected'}</div>
              <div className="text-[12px] text-muted">P(≥ 3.5 pts in 12 m) <b className="text-ink tabular">{Math.round(f.rapid.prob * 100)}%</b></div>
              <ModelTag className="mt-1.5" label={f.rapid.label} metric={`AUC ${f.rapid.auc?.toFixed(2)}`} />
            </div>
          </div>
        </div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
        <Panel>
          <div className="flex flex-wrap items-start gap-x-9 gap-y-5">
            <div>
              <div className="eyebrow">MDS-UPDRS III today</div>
              <div className="mt-2 text-[44px] font-light leading-none text-ink tabular">{f.current.np3.toFixed(0)}</div>
              <div className="mt-3"><BandPill band={f.current.band} /></div>
            </div>
            <BigNumber title="In 12 months" h={f.h12} actual={d.actual.np3_12m} />
            <BigNumber title="In 24 months" h={f.h24} actual={d.actual.np3_24m} />
          </div>
          <div className="mt-6"><ForecastChart f={f} history={history} actual={d.actual} height={280} /></div>
          <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
            Months relative to the latest visit. Dot size on past visits = attention weight of {f.attention?.model ?? 'the sequence model'}, i.e. how much each visit counted for its forecast.
            Green diamonds = what was actually measured later.
          </p>
        </Panel>
        <Panel title="What drives the 12-month forecast" sub={`TreeSHAP points from the average of ${d.base_value.toFixed(1)}`}>
          <Drivers drivers={d.drivers} note="≈ = not recorded at this visit." />
        </Panel>
      </div>

      <Panel title="Visit history">
        <div className="scroll-thin -mx-5 overflow-x-auto">
          <table className="w-full min-w-[720px] text-[12.5px]">
            <thead><tr className="border-b border-line text-left text-[11.5px] text-muted">
              {['Date', 'Month', 'UPDRS III', 'H&Y', 'LEDD', 'State', 'MoCA', 'Putamen SBR', 'Attention'].map((h) => <th key={h} className="px-4 py-2 font-normal">{h}</th>)}
            </tr></thead>
            <tbody className="tabular">
              {[...d.visits].reverse().map((v, i) => (
                <tr key={i} className="border-b border-line/60 last:border-0">
                  <td className="px-4 py-2 text-ink">{v.visit_date ?? '—'}</td>
                  <td className="px-4 py-2 text-muted">{fmt(v.elapsed_months_bl, 0)}</td>
                  <td className="px-4 py-2 text-ink">{fmt(v.NP3TOT, 0)}</td>
                  <td className="px-4 py-2">{fmt(v.nhy_stage, 0)}</td>
                  <td className="px-4 py-2">{fmt(v.ledd, 0)}</td>
                  <td className="px-4 py-2 text-muted">{v.pd_state_on === 1 ? 'ON' : 'OFF'}</td>
                  <td className="px-4 py-2">{fmt(v.moca_total, 0)}</td>
                  <td className="px-4 py-2">{fmt(v.datscan_putamen_sbr, 2)}</td>
                  <td className="px-4 py-2">
                    <div className="h-1 w-16 rounded-full bg-white/[0.05]"><div className="h-full rounded-full bg-[var(--c2)]" style={{ width: `${((v.attention ?? 0) / maxA) * 100}%` }} /></div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  )
}

export default function DoctorPortal() {
  const { patno } = useParams()
  const nav = useNavigate()
  const { data: rows, error, loading } = useApi<PatientRow[]>('/api/patients')
  if (error) return <ErrorBox message={error} />
  if (loading || !rows) return <Loading label="Loading held-out cohort…" />
  const selected = patno ? Number(patno) : (rows.find((r) => r.patno === 3054)?.patno ?? rows[0]?.patno)

  return (
    <div>
      <h1 className="rise-in text-[clamp(28px,3.2vw,40px)] font-light tracking-[-0.02em] text-ink">Doctor portal</h1>
      <p className="mt-2 max-w-3xl text-[14px] text-muted">
        583 PPMI patients the models never saw during training. With a full visit history, each forecast comes from the best model for that horizon,
        and you can compare it with what was actually measured later.
      </p>
      <div className="mt-7 grid gap-5 lg:grid-cols-[290px_minmax(0,1fr)]">
        <div className="lg:sticky lg:top-[84px] lg:h-[calc(100vh-110px)]"><PatientList rows={rows} selected={selected} onSelect={(p) => nav(`/portal/${p}`)} /></div>
        <div className="min-w-0">{selected !== undefined && <Detail key={selected} patno={selected} />}</div>
      </div>
    </div>
  )
}
