import { useEffect, useRef } from 'react'

/** A field of neurons: soma dots, dendrite filaments and signals travelling along axons.
 *  The static network is painted once to an offscreen canvas; only the pulses animate.
 *  anchors (fractions of width/height) get dense bright fibres, used behind the explore orbs. */
type Pt = { x: number; y: number }
type Edge = { a: Pt; c: Pt; b: Pt; w: number }

function rng(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const bez = (e: Edge, t: number): Pt => {
  const u = 1 - t
  return { x: u * u * e.a.x + 2 * u * t * e.c.x + t * t * e.b.x, y: u * u * e.a.y + 2 * u * t * e.c.y + t * t * e.b.y }
}

export default function NeuronField({ intensity = 1, anchors = [], seed = 7, className = '' }: {
  intensity?: number; anchors?: Pt[]; seed?: number; className?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const anchorKey = JSON.stringify(anchors)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const anc: Pt[] = JSON.parse(anchorKey)
    let raf = 0
    let layer: HTMLCanvasElement | null = null
    let edges: Edge[] = []
    let pulses: { e: Edge; t: number; v: number }[] = []
    let W = 0, H = 0, dpr = 1

    const build = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2)
      W = canvas.clientWidth
      H = canvas.clientHeight
      canvas.width = W * dpr
      canvas.height = H * dpr
      const r = rng(seed)
      const n = Math.min(320, Math.round((W * H) / 6500))
      const nodes: (Pt & { s: number; warm: boolean })[] = []
      for (let i = 0; i < n; i++) nodes.push({ x: r() * W, y: r() * H, s: 0.6 + r() ** 3 * 2.6, warm: r() < 0.12 })
      const A = anc.map((p) => ({ x: p.x * W, y: p.y * H }))

      edges = []
      const curve = (a: Pt, b: Pt, w: number, bend = 0.25) => {
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2
        const dx = b.x - a.x, dy = b.y - a.y
        const k = (r() - 0.5) * 2 * bend
        edges.push({ a, b, c: { x: mx - dy * k, y: my + dx * k }, w })
      }
      nodes.forEach((p, i) => {
        nodes.map((q, j) => [j, (p.x - q.x) ** 2 + (p.y - q.y) ** 2] as const)
          .filter(([j]) => j !== i).sort((x, y) => x[1] - y[1]).slice(0, 2 + Math.floor(r() * 2))
          .forEach(([j]) => { if (j > i || r() < 0.3) curve(p, nodes[j], 0.5 + r() * 0.6) })
      })
      A.forEach((p) => {
        nodes.map((q) => [q, Math.hypot(p.x - q.x, p.y - q.y)] as const).sort((x, y) => x[1] - y[1]).slice(0, 16)
          .forEach(([q]) => curve(p, q, 0.9 + r() * 0.8, 0.35))
      })

      // static layer
      layer = document.createElement('canvas')
      layer.width = W * dpr
      layer.height = H * dpr
      const g = layer.getContext('2d')!
      g.scale(dpr, dpr)
      g.globalCompositeOperation = 'lighter'
      g.lineCap = 'round'
      for (const e of edges) {
        g.strokeStyle = `rgba(150, 200, 255, ${0.06 + 0.07 * e.w * intensity})`
        g.lineWidth = 0.5 + e.w * 0.6
        g.beginPath(); g.moveTo(e.a.x, e.a.y); g.quadraticCurveTo(e.c.x, e.c.y, e.b.x, e.b.y); g.stroke()
      }
      // dendrites: short wiggly branches
      for (const p of nodes) {
        const k = 2 + Math.floor(r() * 4)
        for (let i = 0; i < k; i++) {
          let x = p.x, y = p.y, ang = r() * Math.PI * 2
          g.strokeStyle = `rgba(150, 200, 255, ${0.05 * intensity + 0.03})`
          g.lineWidth = 0.6
          g.beginPath(); g.moveTo(x, y)
          const len = 6 + r() * 22 * p.s
          for (let s = 0; s < 4; s++) { ang += (r() - 0.5) * 1.2; x += Math.cos(ang) * len / 4; y += Math.sin(ang) * len / 4; g.lineTo(x, y) }
          g.stroke()
        }
      }
      for (const p of nodes) {
        const rad = p.s * 7
        const grd = g.createRadialGradient(p.x, p.y, 0, p.x, p.y, rad)
        const col = p.warm ? '255, 214, 160' : '170, 215, 255'
        grd.addColorStop(0, `rgba(${col}, ${0.55 * intensity})`)
        grd.addColorStop(1, `rgba(${col}, 0)`)
        g.fillStyle = grd
        g.beginPath(); g.arc(p.x, p.y, rad, 0, Math.PI * 2); g.fill()
        g.fillStyle = `rgba(235, 245, 255, ${0.7 * intensity})`
        g.beginPath(); g.arc(p.x, p.y, p.s * 0.9, 0, Math.PI * 2); g.fill()
      }
      pulses = Array.from({ length: Math.round(edges.length * 0.08) }, () => ({ e: edges[Math.floor(r() * edges.length)], t: r(), v: 0.002 + r() * 0.006 }))
    }

    const frame = () => {
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      if (layer) ctx.drawImage(layer, 0, 0)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.globalCompositeOperation = 'lighter'
      for (const p of pulses) {
        p.t += p.v
        if (p.t > 1) { p.t = 0; p.e = edges[Math.floor(Math.random() * edges.length)] }
        const q = bez(p.e, p.t)
        const a = Math.sin(p.t * Math.PI) * intensity
        const grd = ctx.createRadialGradient(q.x, q.y, 0, q.x, q.y, 6)
        grd.addColorStop(0, `rgba(200, 235, 255, ${0.9 * a})`)
        grd.addColorStop(1, 'rgba(200, 235, 255, 0)')
        ctx.fillStyle = grd
        ctx.beginPath(); ctx.arc(q.x, q.y, 6, 0, Math.PI * 2); ctx.fill()
      }
      ctx.globalCompositeOperation = 'source-over'
      if (!still) raf = requestAnimationFrame(frame)
    }

    build()
    frame()
    const ro = new ResizeObserver(() => { build(); if (still) frame() })
    ro.observe(canvas)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [anchorKey, intensity, seed])

  return <canvas ref={ref} aria-hidden className={`pointer-events-none h-full w-full ${className}`} />
}
