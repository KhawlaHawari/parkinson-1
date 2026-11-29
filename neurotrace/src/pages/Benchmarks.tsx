import { ArrowDownUp, Trophy } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axisProps, Badge, Card, ChartTooltip, ErrorBox, Loading, Note, PageHeader, Segmented, Stat } from '../components/ui'
import { fmt, num, useApi, type Benchmarks as B, type Row } from '../lib/api'

const short = (name: string) => name
  .replace('Fusion: ', '')
  .replace('Model 1: ', '')
  .replace('Model 2: ', '')
  .replace('Model 3: ', '')
  .replace('Cross-Attention Transformer', 'Cross-Attention')
  .replace('Monomodal Neuroimaging', 'Imaging only')
  .replace('Longitudinal ', '')
  .replace('Tabular ', '')

type Metric = 'r2' | 'mae'

export default function Benchmarks() {
  const { data, error, loading } = useApi<B>('/api/benchmarks')
  const [metric, setMetric] = useState<Metric>('r2')
  const [sort, setSort] = useState<{ key: string; asc: boolean }>({ key: 'mae', asc: true })

  const reg = useMemo(() => (data?.results ?? []).filter((r) => String(r.target_horizon).includes('NP3TOT')), [data])
  const cls = useMemo(() => (data?.results ?? []).filter((r) => String(r.target_horizon).includes('Worsening')), [data])

  const chart = useMemo(() => {
    const by: Record<string, { model: string; h12?: number | null; h24?: number | null }> = {}
    for (const r of reg) {
      const m = short(String(r.model_name))
      by[m] ??= { model: m }
      const v = num(r[metric])
      if (String(r.target_horizon).startsWith('+12')) by[m].h12 = metric === 'r2' && v !== null ? v * 100 : v
      else by[m].h24 = metric === 'r2' && v !== null ? v * 100 : v
    }
    return Object.values(by).sort((a, b) => (metric === 'r2' ? (b.h12 ?? 0) - (a.h12 ?? 0) : (a.h12 ?? 99) - (b.h12 ?? 99)))
  }, [reg, metric])

  const best = (h: string) => reg.filter((r) => String(r.target_horizon).startsWith(h))
    .reduce<Row | null>((a, r) => (a === null || (num(r.mae) ?? 99) < (num(a.mae) ?? 99) ? r : a), null)
  const bestAuc = cls.reduce<Row | null>((a, r) => (a === null || (num(r.roc_auc) ?? 0) > (num(a.roc_auc) ?? 0) ? r : a), null)

  const sorted = useMemo(() => [...reg].sort((a, b) => {
    const x = num(a[sort.key]) ?? String(a[sort.key]), y = num(b[sort.key]) ?? String(b[sort.key])
    return (x < y ? -1 : x > y ? 1 : 0) * (sort.asc ? 1 : -1)
  }), [reg, sort])

  if (error) return <ErrorBox message={error} />
  if (loading || !data) return <Loading />

  const b12 = best('+12'), b24 = best('+24')
  const th = (key: string, label: string) => (
    <th className="px-4 py-2.5 font-medium">
      <button className="inline-flex items-center gap-1 hover:text-ink" onClick={() => setSort({ key, asc: sort.key === key ? !sort.asc : key === 'mae' || key === 'rmse' })}>
        {label}<ArrowDownUp className="h-3 w-3 opacity-60" />
      </button>
    </th>
  )

  return (
    <div className="space-y-5">
      <PageHeader title="Model benchmarks" subtitle="Forecasting MDS-UPDRS Part III at +12 and +24 months on 583 held-out PPMI patients that no model saw during training or tuning." />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Stat label="Best at +12 months (lowest MAE)" value={fmt(b12?.mae, 2)} unit="pts" delta={b12 ? short(String(b12.model_name)) : '—'} tone="brand" icon={<Trophy className="h-4 w-4" />} />
        <Stat label="Best at +24 months (lowest MAE)" value={fmt(b24?.mae, 2)} unit="pts" delta={b24 ? short(String(b24.model_name)) : '—'} tone="brand" icon={<Trophy className="h-4 w-4" />} />
        <Stat label="Best rapid-worsening classifier" value={fmt(bestAuc?.roc_auc, 3)} unit="ROC-AUC" delta={bestAuc ? short(String(bestAuc.model_name)).replace(' Classifier', '') : '—'} tone="brand" icon={<Trophy className="h-4 w-4" />} />
      </div>

      <Card
        title={metric === 'r2' ? 'Explained variance (R², %) — higher is better' : 'Mean absolute error (points) — lower is better'}
        subtitle="Regression models, both horizons"
        action={<Segmented size="sm" value={metric} onChange={setMetric} options={[{ value: 'r2', label: 'R²' }, { value: 'mae', label: 'MAE' }]} />}
      >
        <div className="h-[340px]">
          <ResponsiveContainer>
            <BarChart data={chart} margin={{ top: 6, right: 8, bottom: 6, left: -10 }} barGap={3}>
              <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" {...axisProps} interval={0} angle={-18} textAnchor="end" height={70} />
              <YAxis {...axisProps} domain={metric === 'r2' ? [0, 100] : [0, 'auto']} />
              <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip valueFmt={(v) => `${Number(v).toFixed(metric === 'r2' ? 1 : 2)}${metric === 'r2' ? '%' : ' pts'}`} />} />
              <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
              <Bar isAnimationActive={false} dataKey="h12" name="+12 months" fill="var(--c1)" radius={[6, 6, 0, 0]} maxBarSize={34} />
              <Bar isAnimationActive={false} dataKey="h24" name="+24 months" fill="var(--c2)" radius={[6, 6, 0, 0]} maxBarSize={34} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <Card title="Leaderboard" subtitle="Click a column to sort" pad={false}>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full min-w-[640px] text-[13px]">
              <thead>
                <tr className="border-b border-line text-left text-[12px] text-muted">
                  {th('model_name', 'Model')}{th('target_horizon', 'Horizon')}{th('n_samples', 'N')}{th('mae', 'MAE')}{th('rmse', 'RMSE')}{th('r2', 'R²')}{th('pearson_r', 'r')}
                </tr>
              </thead>
              <tbody className="tabular">
                {sorted.map((r, i) => (
                  <tr key={i} className="border-b border-line last:border-0 hover:bg-surface-2">
                    <td className="px-4 py-2.5 font-medium text-ink">{short(String(r.model_name))}</td>
                    <td className="px-4 py-2.5"><Badge tone={String(r.target_horizon).startsWith('+12') ? 'brand' : 'neutral'}>{String(r.target_horizon).slice(0, 3)} m</Badge></td>
                    <td className="px-4 py-2.5 text-muted">{fmt(r.n_samples, 0)}</td>
                    <td className="px-4 py-2.5 font-semibold text-ink">{fmt(r.mae, 2)}</td>
                    <td className="px-4 py-2.5">{fmt(r.rmse, 2)}</td>
                    <td className="px-4 py-2.5">{fmt(r.r2, 3)}</td>
                    <td className="px-4 py-2.5">{fmt(r.pearson_r, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Rapid worsening (≥ 3.5 pts in 12 m)" subtitle="Classifier ROC-AUC; dashed line = 0.5 (chance)">
          <div className="h-[300px]">
            <ResponsiveContainer>
              <BarChart layout="vertical" data={cls.map((r) => ({ model: short(String(r.model_name)).replace(' Classifier', ''), auc: num(r.roc_auc) }))
                .sort((a, b) => (b.auc ?? 0) - (a.auc ?? 0))} margin={{ left: 10, right: 16 }}>
                <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[0.4, 0.8]} {...axisProps} />
                <YAxis type="category" dataKey="model" width={110} {...axisProps} />
                <ReferenceLine x={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
                <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip valueFmt={(v) => Number(v).toFixed(3)} />} />
                <Bar isAnimationActive={false} dataKey="auc" name="ROC-AUC" fill="var(--c5)" radius={[0, 6, 6, 0]} maxBarSize={22} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {data.stats.length > 0 && (
        <Card title="Statistical significance" subtitle="Paired tests on the same test patients — is the MAE difference real?" pad={false}>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full min-w-[760px] text-[13px]">
              <thead>
                <tr className="border-b border-line text-left text-[12px] text-muted">
                  {['Comparison', 'Horizon', 'MAE A', 'MAE B', 'Δ MAE (95% CI)', 'Wilcoxon p', 'Verdict'].map((h) => <th key={h} className="px-4 py-2.5 font-medium">{h}</th>)}
                </tr>
              </thead>
              <tbody className="tabular">
                {data.stats.map((s, i) => {
                  const p = num(s.wilcoxon_p)
                  return (
                    <tr key={i} className="border-b border-line last:border-0 hover:bg-surface-2">
                      <td className="px-4 py-2.5 text-ink">{String(s.comparison)}</td>
                      <td className="px-4 py-2.5 text-muted">{String(s.horizon)}</td>
                      <td className="px-4 py-2.5">{fmt(s.mae_model_a, 2)}</td>
                      <td className="px-4 py-2.5">{fmt(s.mae_model_b, 2)}</td>
                      <td className="px-4 py-2.5">{fmt(s.delta_mae_a_minus_b, 2)} <span className="text-muted">({fmt(s.ci95_delta_low, 2)}, {fmt(s.ci95_delta_high, 2)})</span></td>
                      <td className="px-4 py-2.5">{p === null ? '—' : p < 0.001 ? '< 0.001' : p.toFixed(3)}</td>
                      <td className="px-4 py-2.5">{p !== null && p < 0.05 ? <Badge tone="ok">Significant</Badge> : <Badge>Not significant</Badge>}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <Note>On the 0–132 MDS-UPDRS Part III scale, the clinically meaningful change is about 3.5–5 points, so most models' 12-month errors (~4.7 pts) are close to that threshold.</Note>
    </div>
  )
}
