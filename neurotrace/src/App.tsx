import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import Benchmarks from './pages/Benchmarks'
import Dashboard from './pages/Dashboard'
import DoctorPortal from './pages/DoctorPortal'
import Explore from './pages/Explore'
import Home from './pages/Home'
import MultiplePatients from './pages/MultiplePatients'
import Research from './pages/Research'
import SinglePatient from './pages/SinglePatient'
import SmartphonePage from './pages/Smartphone'

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/explore" element={<Explore />} />
      <Route element={<Layout />}>
        <Route path="/single" element={<SinglePatient />} />
        <Route path="/multiple" element={<MultiplePatients />} />
        <Route path="/portal" element={<DoctorPortal />} />
        <Route path="/portal/:patno" element={<DoctorPortal />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/benchmarks" element={<Benchmarks />} />
        <Route path="/smartphone" element={<SmartphonePage />} />
        <Route path="/research" element={<Research />} />
      </Route>
      {/* links from the previous version */}
      <Route path="/predict" element={<Navigate to="/single" replace />} />
      <Route path="/patients/*" element={<Navigate to="/portal" replace />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
