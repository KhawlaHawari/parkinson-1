import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { TopNav } from '../components/Layout'
import NeuronField from '../components/NeuronField'

type Orb = { to: string; title: string; sub: string; x: number; y: number; size: number; hue: string; core: string; delay: number }

const ORBS: Orb[] = [
  { to: '/single', title: 'Predict one patient', sub: 'Forecast a single visit', x: 0.22, y: 0.36, size: 150, hue: '125,211,252', core: '#e0f6ff', delay: 0 },
  { to: '/multiple', title: 'Predict a cohort', sub: 'Upload many patients', x: 0.76, y: 0.31, size: 128, hue: '165,180,252', core: '#eef0ff', delay: 1.1 },
  { to: '/dashboard', title: 'Dashboard', sub: 'Held-out cohort at a glance', x: 0.5, y: 0.57, size: 140, hue: '96,165,250', core: '#dbeafe', delay: 0.5 },
  { to: '/research', title: 'The research', sub: 'Models, data & findings', x: 0.25, y: 0.76, size: 122, hue: '251,214,150', core: '#fff4dc', delay: 1.6 },
  { to: '/portal', title: 'Doctor portal', sub: 'Follow real patients', x: 0.77, y: 0.73, size: 134, hue: '226,232,240', core: '#ffffff', delay: 0.8 },
]

function rng(seed: number) {
  let s = seed
  return () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646
}

/** a glowing soma with fibres slowly turning inside it */
function Soma({ o, i, active }: { o: Orb; i: number; active: boolean }) {
  const fibres = useMemo(() => {
    const r = rng(97 + i * 13)
    return Array.from({ length: 30 }, () => {
      const a = r() * Math.PI * 2, b = a + Math.PI * (0.6 + r() * 0.8)
      const R = 50
      const p = (t: number, k = 1) => `${50 + Math.cos(t) * R * k},${50 + Math.sin(t) * R * k}`
      return { d: `M${p(a)} Q${p(a + (b - a) / 2 + (r() - 0.5), r() * 0.5)} ${p(b)}`, w: 0.3 + r() * 0.9, o: 0.15 + r() * 0.45 }
    })
  }, [i])
  return (
    <div className="breathe relative rounded-full transition-transform duration-500" style={{
      width: o.size, height: o.size, ['--delay' as string]: `${o.delay}s`,
      transform: active ? 'scale(1.1)' : undefined,
      background: `radial-gradient(circle at 38% 32%, ${o.core} 0%, rgba(${o.hue},0.95) 18%, rgba(${o.hue},0.45) 48%, rgba(${o.hue},0.12) 66%, transparent 72%)`,
      boxShadow: `0 0 ${active ? 110 : 70}px rgba(${o.hue},${active ? 0.55 : 0.32}), inset 0 0 40px rgba(${o.hue},0.5)`,
    } as React.CSSProperties}>
      <svg viewBox="0 0 100 100" className="spin-slow absolute inset-0 h-full w-full rounded-full" style={{ ['--sp' as string]: `${50 + i * 9}s` } as React.CSSProperties}>
        <defs><clipPath id={`c${i}`}><circle cx="50" cy="50" r="47" /></clipPath></defs>
        <g clipPath={`url(#c${i})`} fill="none" stroke="#fff">
          {fibres.map((f, k) => <path key={k} d={f.d} strokeWidth={f.w} strokeOpacity={f.o} />)}
        </g>
        <circle cx="50" cy="50" r="47" fill="none" stroke="#fff" strokeOpacity="0.35" strokeWidth="0.8" />
      </svg>
    </div>
  )
}

export default function Explore() {
  const nav = useNavigate()
  const [hover, setHover] = useState<number | null>(null)
  const [going, setGoing] = useState<number | null>(null)
  const anchors = useMemo(() => ORBS.map((o) => ({ x: o.x, y: o.y })), [])

  const enter = (i: number) => {
    if (going !== null) return
    setGoing(i)
    setTimeout(() => nav(ORBS[i].to), 650)
  }

  return (
    <div className="relative h-screen min-h-[640px] overflow-hidden bg-bg">
      <div className="fade-in absolute inset-0"><NeuronField intensity={1} anchors={anchors} seed={21} /></div>
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_50%,transparent_40%,rgba(4,6,11,0.7))]" />

      <div className="relative z-20 flex flex-col">
        <TopNav transparent />
        <p className="rise-in mt-6 text-center font-mono text-[11px] uppercase tracking-[0.32em] text-muted" style={{ animationDelay: '0.3s' }}>
          Select a neuron to enter
        </p>
      </div>
      {/* orbs share the canvas' coordinate frame so the bright fibres meet them */}
      <div className="pointer-events-none absolute inset-0 z-10">
          {ORBS.map((o, i) => (
            <button key={o.to} onClick={() => enter(i)} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}
              aria-label={`${o.title}: ${o.sub}`}
              className="group pointer-events-auto absolute -translate-x-1/2 -translate-y-1/2 outline-none"
              style={{ left: `${o.x * 100}%`, top: `${o.y * 100}%` }}>
              <div className="rise-in" style={{ animationDelay: `${0.2 + i * 0.12}s` }}>
                <div className="float relative" style={{ ['--fl' as string]: `${6 + i}s`, ['--delay' as string]: `${-i * 1.3}s` } as React.CSSProperties}>
                  <div className="transition-all duration-700" style={going === i ? { transform: 'scale(9)', opacity: 0 } : going !== null ? { opacity: 0.15 } : undefined}>
                    <Soma o={o} i={i} active={hover === i} />
                  </div>
                  <div className={`absolute left-[62%] top-[86%] w-max text-left transition-opacity duration-300 ${going !== null ? 'opacity-0' : ''}`}>
                    <div className={`text-[14px] font-medium transition-colors ${hover === i ? 'text-white' : 'text-ink/90'}`}>{o.title}</div>
                    <div className="text-[12px] text-muted">{o.sub}</div>
                  </div>
                </div>
              </div>
            </button>
          ))}
      </div>
      {going !== null && <div className="dive-veil pointer-events-none absolute inset-0 z-20 bg-bg" />}
    </div>
  )
}
