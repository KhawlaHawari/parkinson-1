import { useEffect, useState } from 'react'

export type PatientRow = {
  patno: number
  age: number | null
  male: number | null
  nhy: number | null
  np3: number | null
  putamen_sbr: number | null
  rapid: number | null
  visits: number | null
  cohort: string | null
}

export type Horizon = {
  pred: number; low: number | null; high: number | null; change: number; band: string | null
  model: string; label: string; mae: number | null; rmse: number | null
}

/** One prediction per target, each from the model that scored best on that target. */
export type Routed = {
  situation: 'history' | 'single_visit'
  current: { np3: number; band: string | null }
  h12: Horizon
  h24: Horizon
  rapid: { prob: number; model: string; label: string; auc: number | null }
  attention: { model: string; weights: (number | null)[] } | null
}

export type Driver = { feature: string; label: string; value: number | null; impact: number; entered: boolean }

export type Route = { input: string; target: string; model: string; label: string; mae: number | null; rmse: number | null; auc: number | null; n: number }

export type Visit = {
  visit_date: string | null
  elapsed_months_bl: number | null
  NP3TOT: number | null
  nhy_stage: number | null
  ledd: number | null
  pd_state_on: number | null
  np3_tremor: number | null
  np3_rigidity: number | null
  np3_bradykinesia: number | null
  np3_axial: number | null
  moca_total: number | null
  datscan_putamen_sbr: number | null
  np2_total: number | null
  attention: number | null
}

export type PatientDetail = {
  profile: Record<string, number | string | null>
  visits: Visit[]
  forecast: Routed
  base_value: number
  drivers: Driver[]
  actual: { np3_12m: number | null; np3_24m: number | null; rapid_12m: number | null }
}

export type Summary = {
  n_test_patients: number
  n_test_visits: number
  rapid_progressors: number
  median_np3: number
}

export type Row = Record<string, string | number | null>

export type Benchmarks = { results: Row[]; stats: Row[] }

export type MPower = {
  severity: Row[]
  comparison: Row[]
  spark: { walking: Row[]; voice: Row[] }
  images: string[]
}

export async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      if (j?.detail) msg = j.detail
    } catch { /* not JSON */ }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}

export async function postJSON<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      if (j?.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* not JSON */ }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}

/** Small fetch hook with loading / error state; refetches when url changes. */
export function useApi<T>(url: string | null) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(!!url)

  useEffect(() => {
    if (!url) return
    let alive = true
    setLoading(true)
    setError(null)
    getJSON<T>(url)
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message || 'Request failed'))
      .finally(() => alive && setLoading(false))
    return () => { alive = false }
  }, [url])

  return { data, error, loading }
}

export const fmt = (v: number | string | null | undefined, digits = 1) =>
  v === null || v === undefined || v === '' || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(digits)

export const num = (v: unknown): number | null =>
  v === null || v === undefined || v === '' || Number.isNaN(Number(v)) ? null : Number(v)

export const shortModel = (label: string) => label.replace('Tabular ', '').replace('Longitudinal ', '')
