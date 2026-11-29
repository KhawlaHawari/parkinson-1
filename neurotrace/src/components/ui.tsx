import clsx from 'clsx'
import { AlertTriangle, Info, Loader2 } from 'lucide-react'
import type { ReactNode } from 'react'

export function Card({ title, subtitle, action, children, className, pad = true }: {
  title?: ReactNode; subtitle?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; pad?: boolean
}) {
  return (
    <section className={clsx('rounded-2xl border border-line bg-surface shadow-[0_1px_2px_rgba(15,23,42,0.04)]', className)}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 border-b border-line px-5 py-4">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">{title}</h2>
            {subtitle && <p className="mt-0.5 text-[13px] text-muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className={clsx(pad && 'p-5')}>{children}</div>
    </section>
  )
}

export function Stat({ label, value, unit, delta, hint, tone = 'neutral', icon }: {
  label: string; value: ReactNode; unit?: string; delta?: ReactNode; hint?: string
  tone?: 'neutral' | 'ok' | 'warn' | 'danger' | 'brand'; icon?: ReactNode
}) {
  const toneCls = {
    neutral: 'text-muted', ok: 'text-ok', warn: 'text-warn', danger: 'text-danger', brand: 'text-brand',
  }[tone]
  return (
    <div className="rounded-2xl border border-line bg-surface p-4" title={hint}>
      <div className="flex items-center justify-between text-[12.5px] font-medium text-muted">
        <span>{label}</span>
        {icon && <span className={toneCls}>{icon}</span>}
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className="tabular text-[26px] font-semibold leading-none tracking-tight text-ink">{value}</span>
        {unit && <span className="text-[13px] text-muted">{unit}</span>}
      </div>
      {delta && <div className={clsx('mt-2 text-[12.5px] font-medium tabular', toneCls)}>{delta}</div>}
    </div>
  )
}

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'ok' | 'warn' | 'danger' | 'brand' }) {
  const cls = {
    neutral: 'bg-surface-2 text-muted',
    ok: 'bg-ok-soft text-ok',
    warn: 'bg-warn-soft text-warn',
    danger: 'bg-danger-soft text-danger',
    brand: 'bg-brand-soft text-brand',
  }[tone]
  return <span className={clsx('inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[12px] font-medium', cls)}>{children}</span>
}

export function Segmented<T extends string>({ value, options, onChange, size = 'md' }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; size?: 'sm' | 'md'
}) {
  return (
    <div role="tablist" className="inline-flex rounded-xl border border-line bg-surface-2 p-1">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          onClick={() => onChange(o.value)}
          className={clsx(
            'rounded-lg font-medium transition-colors',
            size === 'sm' ? 'px-2.5 py-1 text-[12px]' : 'px-3 py-1.5 text-[13px]',
            value === o.value ? 'bg-surface text-ink shadow-sm' : 'text-muted hover:text-ink',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted">
      <Loader2 className="h-4 w-4 animate-spin" /> {label}
    </div>
  )
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-3 rounded-2xl border border-danger/30 bg-danger-soft p-4 text-sm text-danger">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <div>
        <div className="font-semibold">Could not load data</div>
        <div className="mt-0.5 opacity-90">{message}. Is the API running? (<code>uvicorn api.server:app --port 8000</code>)</div>
      </div>
    </div>
  )
}

export function Note({ children, tone = 'brand' }: { children: ReactNode; tone?: 'brand' | 'warn' }) {
  return (
    <div className={clsx('flex items-start gap-2.5 rounded-xl p-3.5 text-[13px] leading-relaxed',
      tone === 'brand' ? 'bg-brand-soft text-ink' : 'bg-warn-soft text-ink')}>
      <Info className={clsx('mt-0.5 h-4 w-4 shrink-0', tone === 'brand' ? 'text-brand' : 'text-warn')} />
      <div>{children}</div>
    </div>
  )
}

export function PageHeader({ title, subtitle, action }: { title: string; subtitle?: ReactNode; action?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-[22px] font-semibold tracking-tight text-ink">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-[14px] text-muted">{subtitle}</p>}
      </div>
      {action}
    </div>
  )
}

/** Shared Recharts tooltip so every chart looks the same in both themes. */
export function ChartTooltip({ active, payload, label, labelFmt, valueFmt }: {
  active?: boolean; payload?: { name?: string; value?: unknown; color?: string; dataKey?: string }[]; label?: unknown
  labelFmt?: (l: unknown) => string; valueFmt?: (v: unknown, name?: string) => string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl border border-line bg-surface px-3 py-2 text-[12.5px] shadow-lg">
      {label !== undefined && <div className="mb-1 font-semibold text-ink">{labelFmt ? labelFmt(label) : String(label)}</div>}
      {payload.filter((p) => p.value !== null && p.value !== undefined).map((p, i) => (
        <div key={i} className="flex items-center gap-2 text-muted">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color }} />
          <span>{p.name}</span>
          <span className="ml-auto pl-3 font-medium text-ink tabular">
            {valueFmt ? valueFmt(p.value, p.name) : Array.isArray(p.value) ? p.value.map((x) => Number(x).toFixed(1)).join(' – ') : Number(p.value).toFixed(2)}
          </span>
        </div>
      ))}
    </div>
  )
}

export const axisProps = {
  stroke: 'var(--muted)',
  tick: { fill: 'var(--muted)', fontSize: 12 },
  tickLine: false,
  axisLine: { stroke: 'var(--border)' },
} as const
