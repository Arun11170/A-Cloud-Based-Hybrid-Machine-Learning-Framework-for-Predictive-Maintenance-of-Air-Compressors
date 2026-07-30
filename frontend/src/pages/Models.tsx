import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { LoadingState, ErrorState } from "@/components/ui/feedback"
import { useHealth, useLatestPrediction } from "@/api/hooks"
import { Activity, BrainCircuit, ShieldAlert, Cpu, Timer, Clock } from "lucide-react"

export default function Models() {
  const { data: health, isLoading: isHealthLoading, error: healthError } = useHealth()
  const { data: prediction, isLoading: isPredLoading, error: predError } = useLatestPrediction()

  if (isHealthLoading || isPredLoading) {
    return (
      <PageContainer>
        <SectionHeader title="Models" />
        <LoadingState title="Loading Models" message="Fetching execution status and model parameters..." />
      </PageContainer>
    )
  }

  if (healthError || predError) {
    return (
      <PageContainer>
        <SectionHeader title="Models" />
        <ErrorState title="Model Error" message="Failed to fetch model status from the cloud API." />
      </PageContainer>
    )
  }

  const formatScore = (val?: number) => val !== undefined && val !== null ? val.toFixed(4) : "N/A"
  const timestamp = prediction?.timestamp ? new Date(prediction.timestamp).toLocaleTimeString() : "N/A"

  // Determine individual model status based on health artifact existence
  const mtscdsStatus = health?.model?.mtscid?.exists ? "ONLINE" : "OFFLINE"
  const eilofStatus = health?.model?.eilof?.exists ? "ONLINE" : "OFFLINE"

  return (
    <PageContainer>
      <SectionHeader 
        title="Models" 
        description="View specific execution status of MTSCDS and EILOF models" 
      />

      <div className="space-y-8">
        {/* MTSCDS Section */}
        <div>
          <h3 className="text-lg font-semibold mb-4 border-b pb-2">MTSCDS (Multivariate Time-Series)</h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              title="Model Status"
              value={mtscdsStatus}
              icon={<Activity className="h-4 w-4" />}
            />
            <MetricCard
              title="Current Score"
              value={formatScore(prediction?.mtscid_score)}
              icon={<BrainCircuit className="h-4 w-4" />}
            />
            <MetricCard
              title="Window Size"
              value="N/A"
              subtitle="Not reported"
              icon={<Cpu className="h-4 w-4" />}
            />
            <MetricCard
              title="Inference Time"
              value="N/A"
              subtitle="Not reported"
              icon={<Timer className="h-4 w-4" />}
            />
            <MetricCard
              title="Last Prediction Time"
              value={timestamp}
              className="md:col-span-2 lg:col-span-4"
            />
          </div>
        </div>

        {/* EILOF Section */}
        <div>
          <h3 className="text-lg font-semibold mb-4 border-b pb-2">EILOF (Incremental Density-Based)</h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              title="Model Status"
              value={eilofStatus}
              icon={<Activity className="h-4 w-4" />}
            />
            <MetricCard
              title="Current Score"
              value={formatScore(prediction?.eilof_score)}
              icon={<BrainCircuit className="h-4 w-4" />}
            />
            <MetricCard
              title="Outlier Score"
              value="N/A"
              subtitle="Not reported"
              icon={<Activity className="h-4 w-4" />}
            />
            <MetricCard
              title="Threshold"
              value="N/A"
              subtitle="Not reported"
              icon={<ShieldAlert className="h-4 w-4" />}
            />
            <MetricCard
              title="Last Prediction Time"
              value={timestamp}
              className="md:col-span-2 lg:col-span-4"
            />
          </div>
        </div>

        {/* Hybrid Decision Section */}
        <div>
          <h3 className="text-lg font-semibold mb-4 border-b pb-2">Hybrid Decision Engine</h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            <MetricCard
              title="Final Health State"
              value={prediction?.health_state || "UNKNOWN"}
              icon={<ShieldAlert className="h-4 w-4" />}
              className="border-primary/20 bg-primary/5"
            />
            <MetricCard
              title="Hybrid Score"
              value={formatScore(prediction?.hybrid_score)}
              icon={<BrainCircuit className="h-4 w-4" />}
            />
            <MetricCard
              title="Decision Timestamp"
              value={prediction?.timestamp ? new Date(prediction.timestamp).toLocaleString() : "N/A"}
              icon={<Clock className="h-4 w-4" />}
            />
          </div>
        </div>
      </div>
    </PageContainer>
  )
}
