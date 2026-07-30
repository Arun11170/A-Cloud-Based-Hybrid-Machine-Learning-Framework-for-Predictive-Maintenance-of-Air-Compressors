import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { LoadingState, ErrorState } from "@/components/ui/feedback"
import { useHealth, useLatestPrediction, useTrainingStatus } from "@/api/hooks"
import { Activity, ShieldAlert, Zap, Cpu, Server, Database, Radio, BookOpen } from "lucide-react"

export default function MachineHealth() {
  const { data: healthData, isLoading: isLoadingHealth, error: healthError } = useHealth()
  const { data: predictionData, isLoading: isLoadingPred } = useLatestPrediction()
  const { data: trainingData, isLoading: isLoadingTrain } = useTrainingStatus()

  if (isLoadingHealth || isLoadingPred || isLoadingTrain) {
    return (
      <PageContainer>
        <SectionHeader title="Machine Health" />
        <LoadingState title="Loading Diagnostics" message="Fetching detailed machine health metrics..." />
      </PageContainer>
    )
  }

  if (healthError) {
    return (
      <PageContainer>
        <SectionHeader title="Machine Health" />
        <ErrorState title="Diagnostic Error" message="Unable to reach the health API." />
      </PageContainer>
    )
  }

  const machineState = predictionData?.health_state || "UNKNOWN"
  const anomalyScore = predictionData?.hybrid_score?.toFixed(4) || "N/A"
  
  // Calculate a mock "overall health percentage" (just visual inverse of anomaly score if valid, bounded to 100)
  let healthPercent = "N/A"
  if (predictionData && predictionData.hybrid_score !== undefined) {
      const hScore = predictionData.hybrid_score;
      // If score is 0, health is 100%. If score is >1.0, health approaches 0%.
      const percent = Math.max(0, Math.min(100, 100 - (hScore * 100)));
      healthPercent = `${percent.toFixed(1)}%`;
  }

  return (
    <PageContainer>
      <SectionHeader 
        title="Machine Health" 
        description="Detailed diagnostic metrics and service states" 
      />
      
      <div className="grid gap-6">
        
        {/* Top Level Diagnostics */}
        <div className="grid gap-4 md:grid-cols-3">
          <MetricCard
            title="Overall Health"
            value={healthPercent}
            icon={<ShieldAlert className="h-4 w-4" />}
            className="border-primary/20 bg-primary/5"
          />
          <MetricCard
            title="Current Machine Status"
            value={machineState}
            icon={<Activity className="h-4 w-4" />}
          />
          <MetricCard
            title="Latest Anomaly Score"
            value={anomalyScore}
            subtitle={predictionData?.timestamp ? `Time: ${new Date(predictionData.timestamp).toLocaleTimeString()}` : ""}
            icon={<Zap className="h-4 w-4" />}
          />
        </div>

        {/* System Component States */}
        <div>
          <h3 className="text-lg font-semibold mb-4">Infrastructure Status</h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            
            <MetricCard
              title="Cloud API"
              value={healthData?.status.toUpperCase() || "UNKNOWN"}
              icon={<Server className="h-4 w-4" />}
            />
            
            <MetricCard
              title="Inference Engine"
              value={healthData?.services.inference_service_running ? "RUNNING" : "STOPPED"}
              icon={<Database className="h-4 w-4" />}
            />

            <MetricCard
              title="ESP32 Device Status"
              value="N/A"
              subtitle="Not reported"
              icon={<Cpu className="h-4 w-4" />}
            />

            <MetricCard
              title="Training Status"
              value={trainingData?.status || "UNKNOWN"}
              icon={<BookOpen className="h-4 w-4" />}
            />
            
            <MetricCard
              title="Network Packets"
              value="N/A"
              subtitle="Received / Uploaded"
              icon={<Radio className="h-4 w-4" />}
            />

          </div>
        </div>

      </div>
    </PageContainer>
  )
}
