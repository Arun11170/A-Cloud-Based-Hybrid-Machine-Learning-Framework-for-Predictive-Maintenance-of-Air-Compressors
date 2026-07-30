import { Suspense, lazy } from "react"
import { Routes, Route } from "react-router-dom"
import AppLayout from "./components/layout/AppLayout"
import { PageContainer } from "@/components/shared/PageContainer"
import { LoadingState } from "@/components/ui/feedback"

// Lazy loaded Pages for bundle optimization
const Overview = lazy(() => import("./pages/Overview"))
const MachineHealth = lazy(() => import("./pages/MachineHealth"))
const LiveMonitoring = lazy(() => import("./pages/LiveMonitoring"))
const LiveCharts = lazy(() => import("./pages/LiveCharts"))
const AIPredictions = lazy(() => import("./pages/AIPredictions"))
const Models = lazy(() => import("./pages/Models"))
const Alerts = lazy(() => import("./pages/Alerts"))
const History = lazy(() => import("./pages/History"))
const LearnMachine = lazy(() => import("./pages/LearnMachine"))
const Settings = lazy(() => import("./pages/Settings"))

// Simple fallback for lazy loading
const PageFallback = () => (
  <PageContainer>
    <div className="flex-1 flex items-center justify-center min-h-[50vh]">
      <LoadingState title="Loading Interface" message="Fetching application module..." />
    </div>
  </PageContainer>
)

function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={
          <Suspense fallback={<PageFallback />}>
            <Overview />
          </Suspense>
        } />
        <Route path="/health" element={
          <Suspense fallback={<PageFallback />}>
            <MachineHealth />
          </Suspense>
        } />
        <Route path="/live" element={
          <Suspense fallback={<PageFallback />}>
            <LiveMonitoring />
          </Suspense>
        } />
        <Route path="/charts" element={
          <Suspense fallback={<PageFallback />}>
            <LiveCharts />
          </Suspense>
        } />
        <Route path="/predictions" element={
          <Suspense fallback={<PageFallback />}>
            <AIPredictions />
          </Suspense>
        } />
        <Route path="/models" element={
          <Suspense fallback={<PageFallback />}>
            <Models />
          </Suspense>
        } />
        <Route path="/alerts" element={
          <Suspense fallback={<PageFallback />}>
            <Alerts />
          </Suspense>
        } />
        <Route path="/history" element={
          <Suspense fallback={<PageFallback />}>
            <History />
          </Suspense>
        } />
        <Route path="/learn" element={
          <Suspense fallback={<PageFallback />}>
            <LearnMachine />
          </Suspense>
        } />
        <Route path="/settings" element={
          <Suspense fallback={<PageFallback />}>
            <Settings />
          </Suspense>
        } />
      </Route>
    </Routes>
  )
}

export default App
