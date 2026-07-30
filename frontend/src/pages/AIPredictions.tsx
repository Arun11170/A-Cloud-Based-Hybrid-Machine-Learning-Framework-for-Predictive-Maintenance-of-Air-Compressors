import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { StatusBadge } from "@/components/shared/StatusBadge"
import { LoadingState, ErrorState, EmptyState } from "@/components/ui/feedback"
import { useLatestPrediction } from "@/api/hooks"
import { BrainCircuit, Target, Zap, Clock, ShieldAlert } from "lucide-react"

export default function AIPredictions() {
  const { data: prediction, isLoading, error } = useLatestPrediction()

  if (isLoading) {
    return (
      <PageContainer>
        <SectionHeader title="AI Predictions" />
        <LoadingState title="Loading Predictions" message="Fetching the latest AI anomaly scores..." />
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer>
        <SectionHeader title="AI Predictions" />
        <ErrorState title="Prediction Error" message="Failed to fetch the latest predictions from the cloud API." />
      </PageContainer>
    )
  }

  if (!prediction) {
    return (
      <PageContainer>
        <SectionHeader title="AI Predictions" />
        <EmptyState title="No Predictions" message="No prediction data has been generated yet." />
      </PageContainer>
    )
  }

  const timestamp = prediction.timestamp ? new Date(prediction.timestamp).toLocaleString() : "N/A"

  // Helper for scores
  const formatScore = (val?: number) => val !== undefined && val !== null ? val.toFixed(4) : "N/A"

  return (
    <PageContainer>
      <SectionHeader 
        title="AI Predictions" 
        description="Advanced anomaly detection results and model confidence"
      >
        <StatusBadge status={prediction.health_state} className="text-sm px-3 py-1" />
      </SectionHeader>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <MetricCard
          title="Overall Health State"
          value={prediction.health_state || "UNKNOWN"}
          icon={<ShieldAlert className="h-4 w-4" />}
          className="md:col-span-2 lg:col-span-3 border-primary/20 bg-primary/5"
        />

        <MetricCard
          title="Hybrid Score"
          value={formatScore(prediction.hybrid_score)}
          subtitle="Aggregated risk level"
          icon={<BrainCircuit className="h-4 w-4" />}
        />

        <MetricCard
          title="MTSCDS Score"
          value={formatScore(prediction.mtscid_score)}
          subtitle="Time-series divergence"
          icon={<Zap className="h-4 w-4" />}
        />

        <MetricCard
          title="EILOF Score"
          value={formatScore(prediction.eilof_score)}
          subtitle="Density-based outlier score"
          icon={<Zap className="h-4 w-4" />}
        />

        <MetricCard
          title="Prediction Confidence"
          value="N/A"
          subtitle="Not reported"
          icon={<Target className="h-4 w-4" />}
        />

        <MetricCard
          title="Decision Timestamp"
          value={timestamp}
          icon={<Clock className="h-4 w-4" />}
          className="md:col-span-2 lg:col-span-2"
        />
      </div>
    </PageContainer>
  )
}
