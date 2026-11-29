import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'

/** Procedural wireframe brain (two folded hemispheres, cerebellum, brainstem) with glowing
 *  nodes, inner light and a floating neural network around it. `diving` flies the camera in. */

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

function glowTexture() {
  const c = document.createElement('canvas')
  c.width = c.height = 128
  const g = c.getContext('2d')!
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64)
  grd.addColorStop(0, 'rgba(255,255,255,1)')
  grd.addColorStop(0.18, 'rgba(210,235,255,0.85)')
  grd.addColorStop(0.45, 'rgba(120,190,255,0.25)')
  grd.addColorStop(1, 'rgba(120,190,255,0)')
  g.fillStyle = grd
  g.fillRect(0, 0, 128, 128)
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = THREE.SRGBColorSpace
  return t
}

/** ridged sum-of-waves noise -> sharp crests like gyri, soft troughs like sulci */
function makeFolds(seed: number) {
  const r = rng(seed)
  const waves = Array.from({ length: 14 }, () => {
    const v = new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).normalize().multiplyScalar(3 + r() * 4.5)
    return { k: v, p: r() * Math.PI * 2 }
  })
  return (p: THREE.Vector3) => {
    let f = 0
    for (const w of waves) f += Math.sin(w.k.dot(p) + w.p)
    f /= Math.sqrt(waves.length)
    return 1 - Math.min(1, Math.abs(f))
  }
}

function hemisphere(side: 1 | -1, folds: (p: THREE.Vector3) => number) {
  const geo = new THREE.IcosahedronGeometry(1, 14)
  const pos = geo.attributes.position as THREE.BufferAttribute
  const v = new THREE.Vector3()
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i)
    let x = v.x * 1.5, y = v.y * 1.02, z = v.z * 0.66
    if (Math.sign(v.z) === -side) z *= 0.28                     // flat medial wall
    if (y < -0.32) y = -0.32 + (y + 0.32) * 0.5                   // flattened base
    const lateral = Math.max(0, v.z * side)
    y -= 0.32 * Math.exp(-((v.x - 0.25) ** 2) / 0.22) * Math.max(0, -v.y) * (0.4 + lateral)  // temporal lobe
    y -= 0.12 * Math.max(0, v.x - 0.55)                           // frontal pole dips
    x -= 0.08 * Math.max(0, -v.x) * Math.max(0, v.y)              // occipital rounds off
    const p = new THREE.Vector3(x, y, z)
    const k = 1 + 0.085 * folds(p.clone().multiplyScalar(1.2))
    p.multiplyScalar(k)
    pos.setXYZ(i, p.x, p.y, p.z + side * 0.69)
  }
  return geo
}

function cerebellum(folds: (p: THREE.Vector3) => number) {
  const geo = new THREE.IcosahedronGeometry(1, 9)
  const pos = geo.attributes.position as THREE.BufferAttribute
  const v = new THREE.Vector3()
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i)
    const k = 1 + 0.05 * Math.sin(v.y * 34) + 0.02 * folds(v)
    pos.setXYZ(i, -1.02 + v.x * 0.52 * k, -0.7 + v.y * 0.33 * k, v.z * 0.98 * k)
  }
  return geo
}

export default function BrainHero({ diving = false, onDived }: { diving?: boolean; onDived?: () => void }) {
  const host = useRef<HTMLDivElement>(null)
  const dive = useRef({ on: false, t0: 0, done: false, cb: onDived })
  dive.current.cb = onDived

  useEffect(() => {
    if (diving && !dive.current.on) { dive.current.on = true; dive.current.t0 = performance.now() }
  }, [diving])

  useEffect(() => {
    const el = host.current
    if (!el) return
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75))
    renderer.setClearColor(0x04060b, 1)
    el.appendChild(renderer.domElement)
    renderer.domElement.style.display = 'block'

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x04060b, 0.07)
    const camera = new THREE.PerspectiveCamera(34, 1, 0.05, 100)
    const tex = glowTexture()
    const disposables: { dispose: () => void }[] = [tex]
    const r = rng(11)
    const folds = makeFolds(5)

    const brain = new THREE.Group()
    scene.add(brain)
    const wireMat = new THREE.LineBasicMaterial({ color: 0x9fd4ff, transparent: true, opacity: 0.16, blending: THREE.AdditiveBlending, depthWrite: false })
    const dotMat = new THREE.PointsMaterial({ color: 0xcfe9ff, size: 0.026, map: tex, transparent: true, opacity: 0.4, blending: THREE.AdditiveBlending, depthWrite: false })
    disposables.push(wireMat, dotMat)

    const surface: THREE.Vector3[] = []
    const addMesh = (geo: THREE.BufferGeometry, opacity = 1) => {
      const wire = new THREE.WireframeGeometry(geo)
      const lines = new THREE.LineSegments(wire, wireMat)
      lines.renderOrder = 1
      brain.add(lines)
      const pos = geo.attributes.position as THREE.BufferAttribute
      const pts: number[] = []
      for (let i = 0; i < pos.count; i += 5) {
        pts.push(pos.getX(i), pos.getY(i), pos.getZ(i))
        if (i % 40 === 0) surface.push(new THREE.Vector3(pos.getX(i), pos.getY(i), pos.getZ(i)))
      }
      const pg = new THREE.BufferGeometry()
      pg.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
      const m = dotMat.clone()
      m.opacity *= opacity
      brain.add(new THREE.Points(pg, m))
      disposables.push(geo, wire, pg, m)
    }
    addMesh(hemisphere(1, folds))
    addMesh(hemisphere(-1, folds))
    addMesh(cerebellum(folds), 0.8)
    const stemGeo = new THREE.CylinderGeometry(0.2, 0.13, 1.15, 20, 16, true)
    stemGeo.translate(0, -0.55, 0)
    stemGeo.rotateZ(-0.32)
    stemGeo.translate(-0.48, -0.42, 0)
    addMesh(stemGeo, 0.6)

    // inner light: soft blobs that make the mesh glow from inside
    const blobs: THREE.Sprite[] = []
    for (let i = 0; i < 16; i++) {
      const m = new THREE.SpriteMaterial({ map: tex, color: new THREE.Color().setHSL(0.57 + r() * 0.05, 0.9, 0.62), transparent: true, opacity: 0.05 + r() * 0.06, blending: THREE.AdditiveBlending, depthWrite: false })
      const s = new THREE.Sprite(m)
      s.position.set((r() - 0.5) * 2.2, (r() - 0.4) * 1.1, (r() - 0.5) * 1.4)
      s.scale.setScalar(0.8 + r() * 1.3)
      brain.add(s); blobs.push(s); disposables.push(m)
    }
    // hot nodes on the surface
    const hot: { s: THREE.Sprite; base: number; ph: number }[] = []
    for (let i = 0; i < 46; i++) {
      const m = new THREE.SpriteMaterial({ map: tex, color: 0xe6f4ff, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false })
      const s = new THREE.Sprite(m)
      s.position.copy(surface[Math.floor(r() * surface.length)])
      const base = 0.05 + r() ** 3 * 0.22
      s.scale.setScalar(base)
      brain.add(s); hot.push({ s, base, ph: r() * Math.PI * 2 }); disposables.push(m)
    }

    // surrounding network
    const net = new THREE.Group()
    scene.add(net)
    const nodes: THREE.Vector3[] = []
    for (let i = 0; i < 110; i++) {
      const dir = new THREE.Vector3(r() - 0.5, (r() - 0.5) * 0.8, r() - 0.5).normalize()
      nodes.push(dir.multiplyScalar(2.1 + r() * 2.6))
    }
    const seg: number[] = []
    nodes.forEach((a, i) => {
      nodes.map((b, j) => [j, a.distanceTo(b)] as const).filter(([j]) => j !== i).sort((x, y) => x[1] - y[1]).slice(0, 2)
        .forEach(([j]) => { if (j > i) seg.push(a.x, a.y, a.z, nodes[j].x, nodes[j].y, nodes[j].z) })
    })
    // a few long axons reaching into the brain
    for (let i = 0; i < 14; i++) {
      const a = nodes[Math.floor(r() * nodes.length)], b = surface[Math.floor(r() * surface.length)]
      seg.push(a.x, a.y, a.z, b.x, b.y, b.z)
    }
    const netGeo = new THREE.BufferGeometry()
    netGeo.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3))
    const netMat = new THREE.LineBasicMaterial({ color: 0x8fc8ff, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false })
    net.add(new THREE.LineSegments(netGeo, netMat))
    const nodeGeo = new THREE.BufferGeometry().setFromPoints(nodes)
    const nodeMat = new THREE.PointsMaterial({ color: 0xd8efff, size: 0.09, map: tex, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false })
    net.add(new THREE.Points(nodeGeo, nodeMat))
    disposables.push(netGeo, netMat, nodeGeo, nodeMat)

    // post-processing
    const composer = new EffectComposer(renderer)
    composer.addPass(new RenderPass(scene, camera))
    const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.7, 0.32, 0.22)
    composer.addPass(bloom)
    composer.addPass(new OutputPass())

    let W = 1, H = 1, wide = true
    const resize = () => {
      W = el.clientWidth; H = el.clientHeight
      wide = W / H > 1.15
      renderer.setSize(W, H)
      composer.setSize(W, H)
      bloom.setSize(W, H)
      camera.aspect = W / H
      camera.updateProjectionMatrix()
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const mouse = { x: 0, y: 0, tx: 0, ty: 0 }
    const onMove = (e: PointerEvent) => { mouse.tx = (e.clientX / window.innerWidth - 0.5) * 2; mouse.ty = (e.clientY / window.innerHeight - 0.5) * 2 }
    window.addEventListener('pointermove', onMove)

    let raf = 0
    const t0 = performance.now()
    const tick = (now: number) => {
      const t = (now - t0) / 1000
      mouse.x += (mouse.tx - mouse.x) * 0.04
      mouse.y += (mouse.ty - mouse.y) * 0.04
      const bx = wide ? 1.05 : 0
      brain.position.set(bx, wide ? 0.05 : 0.35, 0)
      net.position.copy(brain.position)
      brain.rotation.set(0.12 + mouse.y * 0.06, -0.42 + Math.sin(t * 0.18) * 0.22 + mouse.x * 0.12, 0.04)
      net.rotation.y = t * 0.025 + mouse.x * 0.05
      net.rotation.x = mouse.y * 0.03
      hot.forEach((h) => h.s.scale.setScalar(h.base * (0.75 + 0.45 * Math.sin(t * 1.6 + h.ph))))
      blobs.forEach((b, i) => { (b.material as THREE.SpriteMaterial).opacity = 0.06 + 0.04 * Math.sin(t * 0.7 + i) })

      // camera: resting orbit, or the dive into the brain
      const rest = new THREE.Vector3(bx * 0.15, 0.25, wide ? 7.4 : 9.4)
      const d = dive.current
      if (d.on) {
        const k = Math.min(1, (now - d.t0) / 1500)
        const e = k * k * k
        camera.position.lerpVectors(rest, new THREE.Vector3(bx, 0.05, 0.2), e)
        bloom.strength = 0.75 + e * 2.2
        if (k >= 1 && !d.done) { d.done = true; d.cb?.() }
      } else {
        camera.position.copy(rest)
      }
      camera.lookAt(d.on ? brain.position : new THREE.Vector3(bx * 0.15, 0, 0))
      composer.render()
      if (!still || d.on) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    const kick = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick) }
    el.addEventListener('brain:dive', kick)

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      window.removeEventListener('pointermove', onMove)
      el.removeEventListener('brain:dive', kick)
      disposables.forEach((d) => d.dispose())
      composer.dispose()
      renderer.dispose()
      renderer.domElement.remove()
    }
  }, [])

  useEffect(() => {
    if (diving) host.current?.dispatchEvent(new Event('brain:dive'))
  }, [diving])

  return <div ref={host} className="absolute inset-0" aria-label="Three-dimensional wireframe brain" role="img" />
}
