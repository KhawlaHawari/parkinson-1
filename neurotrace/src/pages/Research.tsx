import { Brain, Database, FlaskConical, GitMerge, ShieldCheck, Smartphone, Sparkles, Target } from 'lucide-react'
import type { ReactNode } from 'react'
import { Badge, Card, PageHeader } from '../components/ui'
import { fmt, num, useApi, type Benchmarks, type MPower } from '../lib/api'

function Step({ n, icon, title, children, last }: { n: number; icon: ReactNode; title: string; children: ReactNode; last?: boolean }) {
  return (
    <div className="relative flex gap-5 pb-8">
      {!last && <div className="absolute left-5 top-12 h-[calc(100%-3rem)] w-px bg-gradient-to-b from-brand/60 to-transparent" />}
      <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl border border-brand/40 bg-brand-soft text-brand">{icon}</div>
      <div className="min-w-0 flex-1">
        <div className="text-[11.5px] font-semibold uppercase tracking-[0.2em] text-accent">Phase {n}</div>
        <h3 className="mt-1 text-[17px] font-semibold text-ink">{title}</h3>
        <div className="mt-2 space-y-2 text-[14px] leading-relaxed text-muted">{children}</div>
      </div>
    </div>
  )
}

export default function Research() {
  const { data: b } = useApi<Benchmarks>('/api/benchmarks')
  const { data: m } = useApi<MPower>('/api/mpower')
  const get = (name: string, h: string) => (b?.results ?? []).find((r) => r.model_name === name && String(r.target_horizon).startsWith(h))
  const fusion = (b?.results ?? []).filter((r) => String(r.model_name).startsWith('Fusion:') && String(r.target_horizon).startsWith('+12') && !String(r.model_name).includes('Classifier'))
    .sort((x, y) => (num(x.mae) ?? 99) - (num(y.mae) ?? 99))
  const bestPhone = (m?.severity ?? []).reduce<Record<string, unknown> | null>((a, r) => (!a || (num(r.R2) ?? -9) > (num(a.R2) ?? -9) ? r : a), null)
  const bestClinic = (m?.comparison ?? []).filter((r) => r.dataset === 'PPMI').reduce<Record<string, unknown> | null>((a, r) => (!a || (num(r.R2) ?? -9) > (num(a.R2) ?? -9) ? r : a), null)

  return (
    <div className="space-y-6">
      <PageHeader title="Research summary" subtitle="What was built, how it was tested, and what we found — the whole project on one page." />

      <div className="grid gap-4 sm:grid-cols-3">
        {[
          { icon: <Target className="h-5 w-5" />, q: 'RQ1', t: 'Does visit history improve 12- and 24-month motor forecasts over a single visit?' },
          { icon: <GitMerge className="h-5 w-5" />, q: 'RQ2', t: 'Which way of fusing clinical, biomarker and imaging data works best?' },
          { icon: <Smartphone className="h-5 w-5" />, q: 'RQ3', t: 'Do everyday smartphone recordings add a useful severity signal?' },
        ].map((x) => (
          <Card key={x.q}>
            <div className="flex items-center gap-2 text-brand">{x.icon}<span className="text-[13px] font-semibold">{x.q}</span></div>
            <p className="mt-2 text-[14px] leading-relaxed text-ink">{x.t}</p>
          </Card>
        ))}
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Card title="How the project unfolded">
          <Step n={1} icon={<Database className="h-5 w-5" />} title="Data engineering">
            <p>PPMI: 32,743 visits from 5,426 participants merged across motor exams, non-motor scales, CSF, DaTSCAN and MRI. Patient-level train / validation / test split (583 test patients) computed once and shared by every model.</p>
          </Step>
          <Step n={2} icon={<FlaskConical className="h-5 w-5" />} title="Baselines">
            <p>Tabular XGBoost on the latest visit and a BiLSTM with temporal attention on full visit histories, both forecasting MDS-UPDRS III at +12 and +24 months, plus a rapid-worsening classifier.</p>
          </Step>
          <Step n={3} icon={<Brain className="h-5 w-5" />} title="Imaging-only models">
            <p>DaTSCAN + MRI alone, to measure how much brain imaging predicts by itself.</p>
          </Step>
          <Step n={4} icon={<GitMerge className="h-5 w-5" />} title="Multimodal fusion">
            <p>Early (raw features joined), late (gated mixture of experts), cross-attention transformer and intermediate fusion (per-modality encoders joined mid-network), compared head-to-head.</p>
          </Step>
          <Step n={5} icon={<ShieldCheck className="h-5 w-5" />} title="Statistics & explainability">
            <p>Bootstrap confidence intervals and paired Wilcoxon tests on the same test patients; SHAP and attention maps to see what drives each forecast.</p>
          </Step>
          <Step n={6} icon={<Smartphone className="h-5 w-5" />} title="Smartphone extension (mPower)" last>
            <p>Voice, tapping and balance features extracted from ~46,000 recordings on Apache Spark, then compared with PPMI on the same self-reported severity target.</p>
          </Step>
        </Card>

        <div className="space-y-5">
          <Card title="Key results">
            <ul className="space-y-4 text-[14px] leading-relaxed">
              <li>
                <Badge tone="brand">RQ1</Badge>
                <p className="mt-1.5 text-muted">At +12 m the single-visit XGBoost is best (MAE <b className="text-ink">{fmt(get('Model 1: Tabular XGBoost', '+12')?.mae, 2)}</b> vs. BiLSTM {fmt(get('Model 2: Longitudinal BiLSTM', '+12')?.mae, 2)}). At +24 m the sequence model edges ahead ({fmt(get('Model 2: Longitudinal BiLSTM', '+24')?.mae, 2)} vs. {fmt(get('Model 1: Tabular XGBoost', '+24')?.mae, 2)}) — history matters more for longer horizons, though the difference was not statistically significant.</p>
              </li>
              <li>
                <Badge tone="brand">RQ2</Badge>
                <p className="mt-1.5 text-muted">Best fusion at +12 m: <b className="text-ink">{fusion[0] ? String(fusion[0].model_name).replace('Fusion: ', '') : '—'}</b> (MAE {fmt(fusion[0]?.mae, 2)}).{' '}
                  {(num(fusion[0]?.mae) ?? 99) > (num(get('Model 1: Tabular XGBoost', '+12')?.mae) ?? 0)
                    ? 'No fusion model beat the simple tabular XGBoost: imaging adds little once the motor exam is known'
                    : 'It beats the tabular XGBoost baseline, although imaging on its own predicts far less'}{' '}
                  (imaging alone: R² {fmt(get('Model 3: Monomodal Neuroimaging (XGBoost)', '+12')?.r2, 2)}).</p>
              </li>
              <li>
                <Badge tone="brand">RQ3</Badge>
                <p className="mt-1.5 text-muted">Best phone model R² <b className="text-ink">{fmt(bestPhone?.R2 as number, 2)}</b> ({String(bestPhone?.feature_set ?? '—')}) vs. <b className="text-ink">{fmt(bestClinic?.R2 as number, 2)}</b> for the clinic data. Smartphones carry a real but weak signal, mostly from finger tapping.</p>
              </li>
            </ul>
          </Card>
          <Card title={<span className="inline-flex items-center gap-2"><Sparkles className="h-4 w-4 text-accent" /> What powers the prediction page</span>}>
            <p className="text-[14px] leading-relaxed text-muted">The <b className="text-ink">Tabular XGBoost</b> model: lowest 12-month error, needs only one visit, handles missing tests natively, and gives exact per-feature explanations (TreeSHAP). Its rapid-worsening classifier reaches ROC-AUC {fmt(get('Model 1: Tabular XGBoost Classifier', '+12m')?.roc_auc, 2)}.</p>
          </Card>
          <Card title="Limitations">
            <ul className="list-disc space-y-1.5 pl-5 text-[13.5px] leading-relaxed text-muted">
              <li>PPMI is a research cohort (early, mostly white, well-followed patients); performance in routine care may differ.</li>
              <li>Errors of ~4.7 points are close to the clinically meaningful change (3.5–5 points).</li>
              <li>mPower diagnoses and severity scores are self-reported.</li>
              <li>Not a medical device; for research and teaching only.</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  )
}
