import { ArrowRight } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import BrainHero from '../components/BrainHero'
import { TopNav } from '../components/Layout'

const STATS: [string, string][] = [['5,426', 'PPMI participants'], ['32,743', 'Clinic visits'], ['46,176', 'mPower recordings']]

export default function Home() {
  const nav = useNavigate()
  const [diving, setDiving] = useState(false)

  return (
    <div className="relative min-h-screen overflow-hidden bg-bg">
      <BrainHero diving={diving} onDived={() => nav('/explore')} />
      <div className="pointer-events-none absolute inset-0 bg-[linear-gradient(90deg,rgba(4,6,11,0.92)_0%,rgba(4,6,11,0.5)_36%,transparent_60%)]" />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-bg to-transparent" />

      <div className={`relative z-10 flex min-h-screen flex-col transition-opacity duration-700 ${diving ? 'opacity-0' : ''}`}>
        <TopNav transparent />
        <div className="mx-auto flex w-full max-w-[1320px] flex-1 flex-col justify-center px-5 pb-14 sm:px-8">
          <div className="max-w-[640px]">
            <div className="rise-in flex items-center gap-3 font-mono text-[11px] uppercase tracking-[0.2em] text-brand" style={{ animationDelay: '0.1s' }}>
              <span className="h-px w-8 bg-brand/70" /> Longitudinal multimodal modelling · PPMI
            </div>
            <h1 className="rise-in mt-6 text-[clamp(42px,5.4vw,74px)] font-light leading-[0.98] tracking-[-0.035em] text-ink" style={{ animationDelay: '0.25s' }}>
              Follow Parkinson&rsquo;s disease <span className="text-[#9aa3b5]">before the symptoms speak.</span>
            </h1>
            <p className="rise-in mt-6 max-w-[440px] text-[15.5px] leading-relaxed text-[#b9c1d0]" style={{ animationDelay: '0.45s' }}>
              NeuroTrace fuses clinical data, imaging, biomarkers and smartphone sensors to model how each patient&rsquo;s disease evolves over time.
            </p>
            <button onClick={() => setDiving(true)} className="btn-light rise-in group mt-9" style={{ animationDelay: '0.6s' }}>
              Dive into the brain <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            </button>
          </div>
          <div className="rise-in mt-20 flex flex-wrap gap-x-14 gap-y-6 border-t border-white/[0.07] pt-8 sm:max-w-[560px]" style={{ animationDelay: '0.8s' }}>
            {STATS.map(([v, l]) => (
              <div key={l}>
                <div className="text-[30px] font-light tracking-tight text-ink tabular">{v}</div>
                <div className="mt-1 font-mono text-[10.5px] uppercase tracking-[0.16em] text-muted">{l}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
      {diving && <div className="dive-veil pointer-events-none absolute inset-0 z-20 bg-bg" />}
    </div>
  )
}
