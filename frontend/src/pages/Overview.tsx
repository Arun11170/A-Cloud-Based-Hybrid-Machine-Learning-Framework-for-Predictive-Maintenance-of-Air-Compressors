import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { StatusBadge } from "@/components/shared/StatusBadge"
import { LoadingState, ErrorState } from "@/components/ui/feedback"
import { useHealth, useLatestPrediction, useTrainingStatus } from "@/api/hooks"
import { Activity, BrainCircuit, Cloud, Cpu, Database, Network } from "lucide-react"

export default function Overview() {
  const { data: healthData, isLoading: isLoadingHealth, error: healthError } = useHealth()
  const { data: predictionData, isLoading: isLoadingPred, error: predError } = useLatestPrediction()
  const { data: trainingData, isLoading: isLoadingTrain, error: trainError } = useTrainingStatus()

  if (isLoadingHealth || isLoadingPred || isLoadingTrain) {
    return (
      <PageContainer>
        <SectionHeader title="Overview" />
        <LoadingState title="Loading Overview Data" message="Fetching system health and latest predictions..." />
      </PageContainer>
    )
  }

  if (healthError || predError || trainError) {
    return (
      <PageContainer>
        <SectionHeader title="Overview" />
        <ErrorState title="System Error" message="Failed to connect to the backend services. Ensure FastAPI is running." />
      </PageContainer>
    )
  }

  // Derived states
  const machineState = predictionData?.health_state || "UNKNOWN"
  const anomalyScore = predictionData?.hybrid_score?.toFixed(4) || "N/A"
  const backendStatus = healthData?.status || "UNKNOWN"
  const modelLoaded = healthData?.model.is_loaded ? "ONLINE" : "OFFLINE"
  
  const lastPredictionTime = predictionData?.timestamp 
    ? new Date(predictionData.timestamp).toLocaleString()
    : "N/A"

  const trainingPhase = trainingData?.status || "IDLE"

  return (
    <PageContainer>
      <SectionHeader 
        title="Overview" 
        description="High-level summary of machine health and predictive models"
      >
        <StatusBadge status={machineState} className="text-sm px-3 py-1" />
      </SectionHeader>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          title="Machine State"
          value={machineState}
          subtitle={`Updated: ${lastPredictionTime}`}
          icon={<Activity className="h-4 w-4" />}
        />
        
        <MetricCard
          title="Hybrid Anomaly Score"
          value={anomalyScore}
          subtitle="Aggregated multi-model output"
          icon={<BrainCircuit className="h-4 w-4" />}
        />

        <MetricCard
          title="Model Status"
          value={modelLoaded}
          subtitle={`Version: ${healthData?.model.model_version || "N/A"}`}
          icon={<Network className="h-4 w-4" />}
        />

        <MetricCard
          title="Training Phase"
          value={trainingPhase}
          subtitle={trainingData?.last_training_time ? `Last run: ${new Date(trainingData.last_training_time).toLocaleDateString()}` : "No baseline found"}
          icon={<Database className="h-4 w-4" />}
        />

        <MetricCard
          title="Cloud Backend Status"
          value={backendStatus.toUpperCase()}
          subtitle={`API Uptime: ${healthData?.uptime_seconds ? Math.floor(healthData.uptime_seconds) : "0"}s`}
          icon={<Cloud className="h-4 w-4" />}
        />

        <MetricCard
          title="ESP32 Firmware"
          value="N/A"
          subtitle="Not reported in telemetry"
          icon={<Cpu className="h-4 w-4" />}
        />
      </div>
    </PageContainer>
  )
}
