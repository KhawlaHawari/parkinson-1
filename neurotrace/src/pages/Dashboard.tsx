import { Activity, Pill, TrendingUp, Trophy, Users } from 'lucide-react'
import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axisProps, Badge, Card, ChartTooltip, ErrorBox, Loading, PageHeader, Stat } from '../components/ui'
import { fmt, num, useApi, type Benchmarks } from '../lib/api'

type Bin = { bin: string; count: number }
type Cohort = {
  n_all: number; n_pd: number; cohorts: { name: string; count: number }[]
  np3_hist: Bin[]; age_hist: Bin[]; change_hist: Bin[]; nhy: { stage: string; count: number }[]
  severity_bands: { band: string; count: number }[]
  median_np3: number; median_change_12m: number; rapid_pct: number; on_meds_pct: number; median_age: number; male_pct: number
}

const BAND_COLORS: Record<string, string> = { Mild: 'var(--c4)', Moderate: 'var(--c3)', Severe: 'var(--danger)' }

function Hist({ data, color, xLabel }: { data: Bin[]; color: string; xLabel: string }) {
  return (
    <div className="h-[240px]">
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 6, right: 6, left: -18, bottom: 8 }}>
          <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="bin" {...axisProps} tick={{ fill: 'var(--muted)', fontSize: 10.5 }} interval={0} angle={-30} textAnchor="end" height={46}
            label={{ value: xLabel, position: 'insideBottom', offset: -4, fill: 'var(--muted)', fontSize: 11 }} />
          <YAxis {...axisProps} allowDecimals={false} />
          <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip valueFmt={(v) => `${v} patients`} />} />
          <Bar isAnimationActive={false} dataKey="count" name="Patients" fill={color} radius={[5, 5, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export default function Dashboard() {
  const { data: c, error, loading } = useApi<Cohort>('/api/cohort')
  const { data: bench } = useApi<Benchmarks>('/api/benchmarks')

  const leaders = useMemo(() => {
    const reg = (bench?.results ?? []).filter((r) => String(r.target_horizon).includes('NP3TOT'))
    return ['+12', '+24'].map((h) => reg.filter((r) => String(r.target_horizon).startsWith(h))
      .sort((a, b) => (num(a.mae) ?? 99) - (num(b.mae) ?? 99)).slice(0, 4))
  }, [bench])

  if (error) return <ErrorBox message={error} />
  if (loading || !c) return <Loading />

  const total = c.severity_bands.reduce((s, b) => s + b.count, 0)

  return (
    <div className="space-y-5">
      <PageHeader title="Clinical dashboard" subtitle={`Held-out Parkinson's patients (n = ${c.n_pd}) from the PPMI test split — the reference population behind every forecast.`} />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <Stat label="Parkinson's patients" value={c.n_pd} icon={<Users className="h-4 w-4" />} tone="brand" delta={`of ${c.n_all} held-out participants`} />
        <Stat label="Median UPDRS III" value={fmt(c.median_np3, 0)} unit="pts" icon={<Activity className="h-4 w-4" />} tone="brand" />
        <Stat label="Median 12-month change" value={`${c.median_change_12m >= 0 ? '+' : ''}${fmt(c.median_change_12m, 1)}`} unit="pts" icon={<TrendingUp className="h-4 w-4" />} tone="warn" />
        <Stat label="Rapid progressors" value={fmt(c.rapid_pct, 0)} unit="%" delta="≥ 3.5 pts within 12 m" tone="danger" />
        <Stat label="On dopaminergic therapy" value={fmt(c.on_meds_pct, 0)} unit="%" icon={<Pill className="h-4 w-4" />} delta={`median age ${fmt(c.median_age, 0)} · ${fmt(c.male_pct, 0)}% male`} />
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Severity bands" subtitle="MDS-UPDRS III at latest visit">
          <div className="relative h-[220px]">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={c.severity_bands} dataKey="count" nameKey="band" innerRadius={62} outerRadius={92} paddingAngle={3} stroke="none">
                  {c.severity_bands.map((b) => <Cell key={b.band} fill={BAND_COLORS[b.band]} />)}
                </Pie>
                <Tooltip content={<ChartTooltip valueFmt={(v) => `${v} patients`} />} />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
              <div><div className="text-[26px] font-semibold text-ink">{total}</div><div className="text-[12px] text-muted">patients</div></div>
            </div>
          </div>
          <div className="mt-2 flex justify-center gap-4 text-[12.5px]">
            {c.severity_bands.map((b) => (
              <span key={b.band} className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: BAND_COLORS[b.band] }} />{b.band} <b className="text-ink tabular">{Math.round((b.count / Math.max(1, total)) * 100)}%</b>
              </span>
            ))}
          </div>
        </Card>
        <Card title="Motor severity distribution" subtitle="MDS-UPDRS III, latest visit" className="lg:col-span-2">
          <Hist data={c.np3_hist} color="var(--c1)" xLabel="UPDRS III points" />
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="12-month change" subtitle="Observed change in UPDRS III (clipped at ±20)">
          <Hist data={c.change_hist} color="var(--c3)" xLabel="Δ points" />
        </Card>
        <Card title="Hoehn & Yahr stage">
          <div className="h-[240px]">
            <ResponsiveContainer>
              <BarChart data={c.nhy} margin={{ top: 6, right: 6, left: -18, bottom: 8 }}>
                <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="stage" {...axisProps} />
                <YAxis {...axisProps} allowDecimals={false} />
                <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip valueFmt={(v) => `${v} patients`} />} />
                <Bar isAnimationActive={false} dataKey="count" name="Patients" fill="var(--c2)" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Age at latest visit">
          <Hist data={c.age_hist} color="var(--c5)" xLabel="years" />
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {leaders.map((rows, i) => (
          <Card key={i} title={<span className="inline-flex items-center gap-2"><Trophy className="h-4 w-4 text-warn" /> Top models · {i ? '+24' : '+12'} months</span>}
            action={<Link to="/benchmarks" className="text-[12.5px] text-brand hover:underline">Full leaderboard</Link>} pad={false}>
            <table className="w-full text-[13px]">
              <tbody className="tabular">
                {rows.map((r, j) => (
                  <tr key={j} className="border-b border-line last:border-0">
                    <td className="w-10 px-4 py-2.5"><Badge tone={j === 0 ? 'brand' : 'neutral'}>{j + 1}</Badge></td>
                    <td className="px-2 py-2.5 text-ink">{String(r.model_name).replace(/^(Model \d: |Fusion: )/, '')}</td>
                    <td className="px-4 py-2.5 text-right text-muted">MAE <b className="text-ink">{fmt(r.mae, 2)}</b></td>
                    <td className="px-4 py-2.5 text-right text-muted">R² <b className="text-ink">{fmt(r.r2, 2)}</b></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        ))}
      </div>
    </div>
  )
}
