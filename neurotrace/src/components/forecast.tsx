import clsx from 'clsx'
import type { ReactNode } from 'react'
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { shortModel, type Driver, type Horizon, type Route, type Routed } from '../lib/api'
import { axisProps, ChartTooltip } from './ui'

export function Panel({ children, className, title, sub, action }: { children: ReactNode; className?: string; title?: ReactNode; sub?: ReactNode; action?: ReactNode }) {
  return (
    <section className={clsx('glass rounded-2xl border border-line', className)}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 px-5 pt-5">
          <div>
            {title && <h2 className="text-[15px] font-medium text-ink">{title}</h2>}
            {sub && <p className="mt-0.5 text-[12.5px] text-muted">{sub}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  )
}


export function ModelTag({ label, metric, className }: { label: string; metric?: string; className?: string }) {
  return (
    <span className={clsx('inline-flex items-center gap-1.5 rounded-full border border-line bg-white/[0.03] px-2 py-0.5 font-mono text-[10.5px] text-muted', className)}>
      <span className="h-1.5 w-1.5 rounded-full bg-brand" />{shortModel(label)}{metric && <span className="text-muted/70">· {metric}</span>}
    </span>
  )
}

const bandTone = (b: string | null) => b === 'Mild' ? 'text-ok bg-ok-soft' : b === 'Moderate' ? 'text-warn bg-warn-soft' : b === 'Severe' ? 'text-danger bg-danger-soft' : 'text-muted bg-surface-2'
export function BandPill({ band, suffix }: { band: string | null; suffix?: string }) {
  if (!band) return null
  return <span className={clsx('rounded-md px-2 py-0.5 font-mono text-[11px]', bandTone(band))}>{band}{suffix}</span>
}

export function BigNumber({ title, h, actual }: { title: string; h: Horizon; actual?: number | null }) {
  return (
    <div>
      <div className="eyebrow">{title}</div>
      <div className="mt-2 text-[44px] font-light leading-none tracking-tight text-ink tabular">{h.pred.toFixed(1)}</div>
      <div className="mt-2 font-mono text-[11px] text-muted tabular">
        {h.low !== null && h.high !== null ? `95% range ${h.low.toFixed(1)}–${h.high.toFixed(1)} pts` : '—'}
        <span className={clsx('ml-2', h.change >= 3.5 ? 'text-danger' : 'text-ok')}>{h.change >= 0 ? '+' : ''}{h.change.toFixed(1)}</span>
      </div>
      {actual !== undefined && actual !== null && <div className="mt-1 font-mono text-[11px] text-brand tabular">actual {actual.toFixed(0)}</div>}
      <ModelTag className="mt-3" label={h.label} metric={h.mae !== null ? `MAE ${h.mae.toFixed(2)}` : undefined} />
    </div>
  )
}

type Hist = { month: number; np3: number | null; attention?: number | null }

/** observed history (optional) + today + two forecast points with their 95% bands */
export function ForecastChart({ f, history = [], actual, height = 230 }: { f: Routed; history?: Hist[]; actual?: { np3_12m: number | null; np3_24m: number | null }; height?: number }) {
  const maxA = Math.max(0, ...history.map((h) => h.attention ?? 0))
  // the last 3 years of history keep the 2-year forecast readable next to it
  const past = history.slice(0, -1).filter((h) => h.month >= -36)
  const data = [
    ...past.map((h) => ({ month: h.month, observed: h.np3, attention: h.attention })),
    { month: 0, observed: f.current.np3, forecast: f.current.np3, band: [f.current.np3, f.current.np3] as [number, number], attention: history.at(-1)?.attention },
    { month: 12, forecast: f.h12.pred, band: [f.h12.low ?? f.h12.pred, f.h12.high ?? f.h12.pred], actual: actual?.np3_12m ?? null },
    { month: 24, forecast: f.h24.pred, band: [f.h24.low ?? f.h24.pred, f.h24.high ?? f.h24.pred], actual: actual?.np3_24m ?? null },
  ]
  const tick = (m: number) => (m === 0 ? 'today' : m > 0 ? `+${m} m` : `${Math.round(m)} m`)
  const Dot = (p: { cx?: number | null; cy?: number | null; payload?: { attention?: number | null }; index?: number }) => {
    if (p.cx == null || p.cy == null) return <g key={p.index} />
    const a = maxA > 0 ? (p.payload?.attention ?? 0) / maxA : 0
    return <circle key={p.index} cx={p.cx} cy={p.cy} r={2.5 + a * 5} fill="var(--c2)" fillOpacity={0.35 + a * 0.6} stroke="var(--c2)" strokeWidth={1} />
  }
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -18 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="month" type="number" domain={[past.length ? -36 : 0, 24]} ticks={past.length ? [-36, -24, -12, 0, 12, 24] : [0, 12, 24]}
            tickFormatter={tick} {...axisProps} tick={{ fill: 'var(--muted)', fontSize: 11 }} />
          <YAxis {...axisProps} tick={{ fill: 'var(--muted)', fontSize: 11 }} domain={[0, 'auto']} allowDecimals={false} />
          <Tooltip content={<ChartTooltip labelFmt={(l) => tick(Number(l))} valueFmt={(v) => Array.isArray(v) ? v.map((x) => Number(x).toFixed(1)).join(' – ') : Number(v).toFixed(1)} />} />
          <Area dataKey="band" name="95% range" stroke="none" fill="var(--c1)" fillOpacity={0.12} isAnimationActive={false} />
          {past.length > 0 && <Line dataKey="observed" name="Observed" stroke="var(--c2)" strokeWidth={1.6} dot={Dot} isAnimationActive={false} connectNulls />}
          <Line dataKey="forecast" name="Forecast" stroke="var(--c1)" strokeWidth={2} strokeDasharray={past.length ? '5 4' : undefined}
            dot={{ r: 3.5, fill: 'var(--c1)', strokeWidth: 0 }} isAnimationActive={false} connectNulls />
          {actual && <Scatter dataKey="actual" name="Actual" fill="var(--c4)" shape="diamond" />}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

export function Drivers({ drivers, note }: { drivers: Driver[]; note?: ReactNode }) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.impact)), 0.01)
  return (
    <div>
      <div className="space-y-2">
        {drivers.map((d) => (
          <div key={d.feature} className="grid grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)_48px] items-center gap-3 text-[12.5px]">
            <div className="truncate text-ink/90" title={d.label}>{d.label}{!d.entered && <span className="ml-1 text-muted" title="Not entered">≈</span>}</div>
            <div className="h-1.5 rounded-full bg-white/[0.04]">
              <div className="h-full rounded-full" style={{ width: `${(Math.abs(d.impact) / max) * 100}%`, background: d.impact > 0 ? 'var(--danger)' : 'var(--ok)', opacity: 0.85 }} />
            </div>
            <div className={clsx('text-right font-mono text-[11.5px] tabular', d.impact > 0 ? 'text-danger' : 'text-ok')}>{d.impact > 0 ? '+' : ''}{d.impact.toFixed(1)}</div>
          </div>
        ))}
      </div>
      {note && <p className="mt-3 text-[11.5px] leading-relaxed text-muted">{note}</p>}
    </div>
  )
}

const TARGET = { '12m': 'UPDRS III at +12 m', '24m': 'UPDRS III at +24 m', rapid: 'Rapid worsening' } as Record<string, string>
const INPUT = { history: 'With visit history', single_visit: 'From a single visit' } as Record<string, string>

/** "which model answers which question" table */
export function RoutingTable({ routes, highlight }: { routes: Route[]; highlight?: string }) {
  const inputs = ['single_visit', 'history']
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[420px] text-[12.5px]">
        <thead><tr className="text-left text-muted"><th className="pb-2 font-normal" />{inputs.map((i) => <th key={i} className={clsx('pb-2 font-normal', highlight === i && 'text-ink')}>{INPUT[i]}</th>)}</tr></thead>
        <tbody>
          {['12m', '24m', 'rapid'].map((t) => (
            <tr key={t} className="border-t border-line">
              <td className="py-2 pr-3 text-muted">{TARGET[t]}</td>
              {inputs.map((i) => {
                const r = routes.find((x) => x.input === i && x.target === t)
                return (
                  <td key={i} className={clsx('py-2 pr-3', highlight && highlight !== i && 'opacity-50')}>
                    {r ? <><span className="text-ink">{shortModel(r.label)}</span> <span className="font-mono text-[10.5px] text-muted">{t === 'rapid' ? `AUC ${r.auc?.toFixed(2)}` : `MAE ${r.mae?.toFixed(2)}`}</span></> : '—'}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
