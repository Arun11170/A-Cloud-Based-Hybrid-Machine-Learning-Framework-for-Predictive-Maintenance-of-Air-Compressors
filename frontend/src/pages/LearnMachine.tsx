import { useState } from "react"
import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { StatusBadge } from "@/components/shared/StatusBadge"
import { LoadingState, ErrorState } from "@/components/ui/feedback"
import { 
  useTrainingStatus, 
  useStartTrainingMutation, 
  useRetrainMutation, 
  useCancelTrainingMutation 
} from "@/api/hooks"
import { Activity, Play, RotateCw, XCircle, Clock, Server, Timer } from "lucide-react"

export default function LearnMachine() {
  const { data: statusData, isLoading, error } = useTrainingStatus()
  const startMutation = useStartTrainingMutation()
  const retrainMutation = useRetrainMutation()
  const cancelMutation = useCancelTrainingMutation()
  
  const [actionMsg, setActionMsg] = useState<{type: 'success' | 'error', text: string} | null>(null)

  const handleStart = async () => {
    if (!window.confirm("Are you sure you want to start learning? This will collect telemetry for 1 hour to build a baseline.")) return
    try {
      await startMutation.mutateAsync({ duration_hours: 1 })
      setActionMsg({ type: 'success', text: 'Learning sequence initiated.' })
    } catch (e: any) {
      setActionMsg({ type: 'error', text: e.message || 'Failed to start learning.' })
    }
  }

  const handleRetrain = async () => {
    if (!window.confirm("Are you sure you want to retrain the models with the current data?")) return
    try {
      await retrainMutation.mutateAsync()
      setActionMsg({ type: 'success', text: 'Retraining initiated.' })
    } catch (e: any) {
      setActionMsg({ type: 'error', text: e.message || 'Failed to retrain models.' })
    }
  }

  const handleCancel = async () => {
    if (!window.confirm("Are you sure you want to cancel the current training process?")) return
    try {
      await cancelMutation.mutateAsync()
      setActionMsg({ type: 'success', text: 'Training cancelled.' })
    } catch (e: any) {
      setActionMsg({ type: 'error', text: e.message || 'Failed to cancel training.' })
    }
  }

  if (isLoading) {
    return (
      <PageContainer>
        <SectionHeader title="Learn Machine" />
        <LoadingState title="Loading Status" message="Fetching machine learning orchestration state..." />
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer>
        <SectionHeader title="Learn Machine" />
        <ErrorState title="Orchestrator Error" message="Failed to connect to the ML orchestration engine." />
      </PageContainer>
    )
  }

  const currentStatus = statusData?.status || "UNKNOWN"
  const isBusy = currentStatus === "LEARNING" || currentStatus === "TRAINING"
  
  return (
    <PageContainer>
      <SectionHeader 
        title="Learn Machine" 
        description="Manage anomaly detection baseline training and model updates"
      >
        <StatusBadge status={currentStatus === "IDLE" ? "HEALTHY" : currentStatus === "ERROR" ? "CRITICAL" : "WARNING"} />
      </SectionHeader>

      {actionMsg && (
        <div className={`p-4 mb-6 rounded-md flex items-center justify-between ${actionMsg.type === 'success' ? 'bg-emerald-500/10 text-emerald-600 border border-emerald-500/20' : 'bg-destructive/10 text-destructive border border-destructive/20'}`}>
          <span className="text-sm font-medium">{actionMsg.text}</span>
          <button onClick={() => setActionMsg(null)} className="opacity-50 hover:opacity-100">
            <XCircle className="h-4 w-4" />
          </button>
        </div>
      )}

      <div className="grid gap-6 md:grid-cols-2">
        {/* State Metrics */}
        <div className="space-y-4">
          <h3 className="text-lg font-semibold border-b pb-2">Training Status</h3>
          <div className="grid gap-4 sm:grid-cols-2">
            <MetricCard
              title="Current Status"
              value={currentStatus}
              icon={<Activity className="h-4 w-4" />}
            />
            <MetricCard
              title="Current Phase"
              value={isBusy ? currentStatus : "IDLE"}
              icon={<Server className="h-4 w-4" />}
            />
            <MetricCard
              title="Last Training Time"
              value={statusData?.last_training_time ? new Date(statusData.last_training_time).toLocaleString() : "N/A"}
              icon={<Clock className="h-4 w-4" />}
            />
            <MetricCard
              title="Duration"
              value={statusData?.last_training_summary?.training_duration_seconds 
                ? `${statusData.last_training_summary.training_duration_seconds.toFixed(1)}s` 
                : "N/A"}
              icon={<Timer className="h-4 w-4" />}
            />
            <MetricCard
              title="Progress"
              value="N/A"
              subtitle="Not reported"
              icon={<Activity className="h-4 w-4" />}
            />
            <MetricCard
              title="Current Model State"
              value={statusData?.last_training_summary ? "TRAINED" : "NO_BASELINE"}
              icon={<Server className="h-4 w-4" />}
            />
          </div>
        </div>

        {/* Controls */}
        <div className="space-y-4">
          <h3 className="text-lg font-semibold border-b pb-2">Orchestration Controls</h3>
          
          <div className="flex flex-col gap-3">
            <button
              onClick={handleStart}
              disabled={isBusy || startMutation.isPending}
              className="flex items-center gap-3 w-full p-4 border rounded-md text-left transition-colors bg-card hover:bg-muted disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <div className="h-10 w-10 rounded-full bg-primary/10 flex items-center justify-center">
                <Play className="h-5 w-5 text-primary" />
              </div>
              <div>
                <div className="font-semibold">Start Learning</div>
                <div className="text-sm text-muted-foreground">Collect fresh baseline telemetry and train a new model.</div>
              </div>
            </button>

            <button
              onClick={handleRetrain}
              disabled={isBusy || retrainMutation.isPending}
              className="flex items-center gap-3 w-full p-4 border rounded-md text-left transition-colors bg-card hover:bg-muted disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <div className="h-10 w-10 rounded-full bg-secondary/10 flex items-center justify-center">
                <RotateCw className="h-5 w-5 text-secondary-foreground" />
              </div>
              <div>
                <div className="font-semibold">Retrain Models</div>
                <div className="text-sm text-muted-foreground">Force retrain the models using existing historical telemetry data.</div>
              </div>
            </button>

            <button
              onClick={handleCancel}
              disabled={!isBusy || cancelMutation.isPending}
              className="flex items-center gap-3 w-full p-4 border rounded-md text-left transition-colors border-destructive/30 bg-destructive/5 hover:bg-destructive/10 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <div className="h-10 w-10 rounded-full bg-destructive/10 flex items-center justify-center">
                <XCircle className="h-5 w-5 text-destructive" />
              </div>
              <div>
                <div className="font-semibold text-destructive">Cancel Operation</div>
                <div className="text-sm text-destructive/80">Interrupt any currently active learning or training sequence.</div>
              </div>
            </button>
          </div>
        </div>
      </div>
    </PageContainer>
  )
}
