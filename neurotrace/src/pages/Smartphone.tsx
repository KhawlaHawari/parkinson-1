import { Footprints, Hand, Mic, Smartphone, Stethoscope } from 'lucide-react'
import { useMemo } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { axisProps, Badge, Card, ChartTooltip, ErrorBox, Loading, Note, PageHeader, Stat } from '../components/ui'
import { fmt, num, useApi, type MPower, type Row } from '../lib/api'

function bestPerSet(rows: Row[]) {
  const best: Record<string, Row> = {}
  for (const r of rows) {
    const k = `${r.dataset ?? 'mPower'}|${r.feature_set}`
    if (!best[k] || (num(r.R2) ?? -9) > (num(best[k].R2) ?? -9)) best[k] = r
  }
  return Object.values(best).filter((r) => !/people\)/.test(String(r.feature_set)))
}

const ICONS: Record<string, typeof Mic> = { Voice: Mic, Tapping: Hand, Walking: Footprints }

export default function SmartphonePage() {
  const { data, error, loading } = useApi<MPower>('/api/mpower')

  const comp = useMemo(() => bestPerSet(data?.comparison ?? [])
    .map((r) => ({
      label: `${r.dataset === 'PPMI' ? 'PPMI' : 'mPower'} · ${String(r.feature_set).replace(' (all modalities + demo)', '').replace(' (per-modality XGBoost, averaged)', '').replace(' (motor + non-motor + biomarkers + demo)', '')}`,
      dataset: String(r.dataset),
      r2: Math.max(-0.05, num(r.R2) ?? 0),
      sd: num(r.R2_sd) ?? 0,
      model: String(r.model),
      n: num(r.n_people),
      mae_pct: num(r.MAE_pct_of_scale),
    }))
    .sort((a, b) => b.r2 - a.r2), [data])

  const spark = useMemo(() => {
    const w = data?.spark.walking ?? [], v = data?.spark.voice ?? []
    const cores = [...new Set([...w, ...v].map((r) => num(r.cores)).filter((c): c is number => c !== null))].sort((a, b) => a - b)
    return cores.map((c) => ({
      cores: c,
      ideal: c / (cores[0] ?? 1),
      walking: num(w.find((r) => num(r.cores) === c)?.speedup),
      voice: num(v.find((r) => num(r.cores) === c)?.speedup),
    }))
  }, [data])

  if (error) return <ErrorBox message={error} />
  if (loading || !data) return <Loading />

  const sev = bestPerSet(data.severity)
  const pick = (name: string) => sev.find((r) => r.feature_set === name)
  const modalities = ['Voice only', 'Tapping only', 'Walking only'].map((n) => ({ n, r: pick(n) }))
  const best = sev.reduce<Row | null>((a, r) => (a === null || (num(r.R2) ?? -9) > (num(a.R2) ?? -9) ? r : a), null)
  const ppmiBest = bestPerSet(data.comparison).filter((r) => r.dataset === 'PPMI')
    .reduce<Row | null>((a, r) => (a === null || (num(r.R2) ?? -9) > (num(a.R2) ?? -9) ? r : a), null)

  return (
    <div className="space-y-5">
      <PageHeader
        title="Smartphone sensing (mPower)"
        subtitle="Can 30-second phone tests estimate Parkinson's severity? Target: self-reported MDS-UPDRS Part II (daily-life motor difficulties), predicted for people the model never saw."
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {modalities.map(({ n, r }) => {
          const Icon = ICONS[n.split(' ')[0]] ?? Smartphone
          const v = num(r?.R2)
          return (
            <Stat key={n} label={n.replace(' only', '')} value={v === null ? '—' : fmt(Math.max(0, v), 2)} unit="R²"
              delta={r ? `${fmt(r.n_people, 0)} people · ${r.model}` : 'no data'} icon={<Icon className="h-4 w-4" />}
              tone={v !== null && v > 0.1 ? 'brand' : 'neutral'} />
          )
        })}
        <Stat label="Clinic exam (PPMI)" value={fmt(ppmiBest?.R2, 2)} unit="R²" delta={ppmiBest ? `${fmt(ppmiBest.n_people, 0)} patients · ${ppmiBest.model}` : '—'}
          icon={<Stethoscope className="h-4 w-4" />} tone="ok" />
      </div>

      <Card title="Phone vs. clinic: same severity target" subtitle="Best model per input set · R² from 5×5-fold cross-validation (error bar = ±1 SD over repeats)">
        <div style={{ height: Math.max(320, comp.length * 30) }}>
          <ResponsiveContainer>
            <BarChart layout="vertical" data={comp} margin={{ left: 10, right: 24, top: 4 }}>
              <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" horizontal={false} />
              <XAxis type="number" domain={[0, 'auto']} {...axisProps} />
              <YAxis type="category" dataKey="label" width={290} {...axisProps} tick={{ fill: 'var(--muted)', fontSize: 11.5 }} />
              <ReferenceLine x={0} stroke="var(--border)" />
              <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip valueFmt={(v) => `R² ${Number(v).toFixed(3)}`} />} />
              <Bar isAnimationActive={false} dataKey="r2" name="R²" radius={[0, 6, 6, 0]} maxBarSize={20}>
                {comp.map((c, i) => <Cell key={i} fill={c.dataset === 'PPMI' ? 'var(--c1)' : 'var(--c3)'} />)}
                <ErrorBar dataKey="sd" width={4} stroke="var(--muted)" direction="x" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-4 text-[12.5px] text-muted">
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[var(--c3)]" />mPower smartphone</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[var(--c1)]" />PPMI clinic</span>
          <span>Negative R² shown as 0 (worse than predicting the average).</span>
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Key findings">
          <ul className="space-y-3 text-[13.5px] leading-relaxed text-ink">
            <li className="flex gap-2"><Badge tone="brand">1</Badge><span><b>Tapping carries the signal.</b> Best phone result: {String(best?.feature_set ?? '—')} (R² {fmt(best?.R2, 2)}). Irregular rhythm, poor accuracy and fatigue track severity.</span></li>
            <li className="flex gap-2"><Badge tone="brand">2</Badge><span><b>Voice and resting tremor add little</b> beyond demographics on this cohort; fusing all phone tests did not beat tapping + demographics.</span></li>
            <li className="flex gap-2"><Badge tone="brand">3</Badge><span><b>The clinic exam explains about 3× more</b> severity variance — even when PPMI is cut to the same 314-person size, so it is data quality, not quantity.</span></li>
            <li className="flex gap-2"><Badge tone="warn">!</Badge><span>The published DAT-PD paper reports R² 0.93 on mPower voice; we could not reproduce anything close with an honest, person-level split.</span></li>
          </ul>
        </Card>

        <Card title="Big-data pipeline: Spark scaling" subtitle="Feature extraction speed-up vs. 1 core (local mode)">
          {spark.length ? (
            <div className="h-[280px]">
              <ResponsiveContainer>
                <LineChart data={spark} margin={{ top: 6, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" />
                  <XAxis dataKey="cores" {...axisProps} label={{ value: 'cores', position: 'insideBottomRight', offset: -2, fill: 'var(--muted)', fontSize: 12 }} />
                  <YAxis {...axisProps} />
                  <Tooltip content={<ChartTooltip labelFmt={(l) => `${l} cores`} valueFmt={(v) => `${Number(v).toFixed(2)}×`} />} />
                  <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
                  <Line dataKey="ideal" name="Ideal (linear)" stroke="var(--muted)" strokeDasharray="5 5" dot={false} />
                  <Line dataKey="walking" name="Walking (I/O-bound)" stroke="var(--c2)" strokeWidth={2.2} connectNulls />
                  <Line dataKey="voice" name="Voice (CPU-bound)" stroke="var(--c5)" strokeWidth={2.2} connectNulls />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : <div className="py-10 text-center text-sm text-muted">Run <code>src/mpower_spark_features.py benchmark</code> to populate.</div>}
        </Card>
      </div>

      {data.images.includes('mpower_severity_shap.png') && (
        <Card title="What the fusion model looks at" subtitle="SHAP values, early-fusion XGBoost — red = high feature value, right = pushes predicted severity up">
          <img src="/report/mpower_severity_shap.png" alt="SHAP summary plot of the top 20 smartphone features" className="mx-auto max-h-[640px] rounded-xl bg-white p-2" />
        </Card>
      )}

      <Note>mPower participants self-report their diagnosis and answer only 10 of the 13 Part II items (0–40 scale); PPMI uses all 13 (0–52). R² is compared because it does not depend on the scale range.</Note>
    </div>
  )
}
