import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { MetricCard } from "@/components/shared/MetricCard"
import { LoadingState, ErrorState, EmptyState } from "@/components/ui/feedback"
import { useLatestTelemetry } from "@/api/hooks"
import { Thermometer, Activity, Clock } from "lucide-react"

export default function LiveMonitoring() {
  const { data: telemetry, isLoading, error } = useLatestTelemetry()

  if (isLoading) {
    return (
      <PageContainer>
        <SectionHeader title="Live Monitoring" />
        <LoadingState title="Loading Sensor Data" message="Waiting for latest telemetry packet..." />
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer>
        <SectionHeader title="Live Monitoring" />
        <ErrorState title="Telemetry Error" message="Failed to fetch the latest sensor readings from the cloud API." />
      </PageContainer>
    )
  }

  if (!telemetry) {
    return (
      <PageContainer>
        <SectionHeader title="Live Monitoring" />
        <EmptyState title="No Telemetry" message="No data has been received from the device yet." />
      </PageContainer>
    )
  }

  const timestamp = telemetry.created_at ? new Date(telemetry.created_at).toLocaleString() : "N/A"
  
  // Format numeric values safely
  const formatVal = (val?: number) => val !== undefined && val !== null ? val.toFixed(2) : "N/A"

  return (
    <PageContainer>
      <SectionHeader 
        title="Live Monitoring" 
        description="Real-time device and environmental sensor metrics" 
      />

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <MetricCard
          title="Last Packet Received"
          value={timestamp}
          icon={<Clock className="h-4 w-4" />}
          className="md:col-span-2 lg:col-span-3"
        />

        <MetricCard
          title="Temperature"
          value={formatVal(telemetry.temperature)}
          subtitle="Celsius (°C)"
          icon={<Thermometer className="h-4 w-4" />}
        />

        <MetricCard
          title="Acceleration X"
          value={formatVal(telemetry.acc_x)}
          subtitle="g-force"
          icon={<Activity className="h-4 w-4" />}
        />

        <MetricCard
          title="Acceleration Y"
          value={formatVal(telemetry.acc_y)}
          subtitle="g-force"
          icon={<Activity className="h-4 w-4" />}
        />

        <MetricCard
          title="Acceleration Z"
          value={formatVal(telemetry.acc_z)}
          subtitle="g-force"
          icon={<Activity className="h-4 w-4" />}
        />
      </div>
    </PageContainer>
  )
}
