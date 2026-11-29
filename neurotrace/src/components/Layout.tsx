import clsx from 'clsx'
import { Menu, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import NeuronField from './NeuronField'

const LINKS = [
  { to: '/explore', label: 'Explore' },
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/single', label: 'Single patient' },
  { to: '/multiple', label: 'Multiple patients' },
]

export function Logo() {
  return (
    <Link to="/" className="flex items-center gap-2.5 text-[15px] font-semibold tracking-tight text-ink">
      <span className="relative grid h-3 w-3 place-items-center">
        <span className="absolute h-3 w-3 rounded-full bg-brand/40 blur-[3px]" />
        <span className="h-2 w-2 rounded-full bg-brand" />
      </span>
      NeuroTrace
    </Link>
  )
}

export function TopNav({ transparent = false }: { transparent?: boolean }) {
  const [open, setOpen] = useState(false)
  const loc = useLocation()
  useEffect(() => { setOpen(false) }, [loc.pathname])
  const item = ({ isActive }: { isActive: boolean }) =>
    clsx('rounded-full px-3 py-1.5 text-[13px] transition-colors', isActive ? 'bg-white/[0.08] text-ink' : 'text-muted hover:text-ink')

  return (
    <header className={clsx('no-print sticky top-0 z-40 border-b border-white/[0.06]', transparent ? 'bg-transparent' : 'bg-bg/70 backdrop-blur-md')}>
      <div className="mx-auto flex h-16 max-w-[1320px] items-center justify-between px-5 sm:px-8">
        <Logo />
        <nav className="hidden items-center gap-1 md:flex">
          {LINKS.map((l) => <NavLink key={l.to} to={l.to} className={item}>{l.label}</NavLink>)}
          <NavLink to="/portal" className={({ isActive }) => clsx('ml-2 rounded-full px-4 py-1.5 text-[13px] font-medium text-[#05070c] transition-all',
            isActive ? 'bg-brand' : 'bg-[#eef2f8] hover:shadow-[0_0_24px_rgba(125,211,252,0.35)]')}>
            Doctor portal
          </NavLink>
        </nav>
        <button aria-label="Menu" onClick={() => setOpen(!open)} className="rounded-lg p-2 text-muted md:hidden">
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>
      {open && (
        <nav className="flex flex-col gap-1 border-t border-white/[0.06] bg-bg/95 px-5 py-3 md:hidden">
          {[...LINKS, { to: '/portal', label: 'Doctor portal' }].map((l) => <NavLink key={l.to} to={l.to} className={item}>{l.label}</NavLink>)}
        </nav>
      )}
    </header>
  )
}

/** App pages: a dim neuron field behind frosted panels. */
export default function Layout() {
  const loc = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [loc.pathname])
  return (
    <div className="relative min-h-screen">
      <div className="pointer-events-none fixed inset-0 opacity-60"><NeuronField intensity={0.45} seed={3} /></div>
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(1100px_650px_at_50%_10%,transparent,rgba(4,6,11,0.8))]" />
      <div className="relative z-10 flex min-h-screen flex-col">
        <TopNav />
        <main className="mx-auto w-full max-w-[1320px] flex-1 px-5 py-8 sm:px-8 lg:py-10"><Outlet /></main>
        <footer className="no-print px-5 pb-8 text-center font-mono text-[10.5px] uppercase tracking-[0.14em] text-muted/70">
          Research tool built on PPMI data. Not a medical device; it does not replace clinical judgment.
        </footer>
      </div>
    </div>
  )
}
