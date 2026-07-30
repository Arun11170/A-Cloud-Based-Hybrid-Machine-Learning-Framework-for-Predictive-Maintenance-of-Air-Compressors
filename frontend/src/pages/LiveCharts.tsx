
import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { ChartContainer } from "@/components/shared/ChartContainer"
import { LoadingState, ErrorState, EmptyState } from "@/components/ui/feedback"
import { useTelemetryHistory } from "@/api/hooks"
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip } from "recharts"

export default function LiveCharts() {
  const { data, isLoading, error } = useTelemetryHistory(60) // Get last 60 points

  if (isLoading) {
    return (
      <PageContainer>
        <SectionHeader title="Live Charts" />
        <LoadingState title="Loading Time Series" message="Aggregating telemetry history..." />
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer>
        <SectionHeader title="Live Charts" />
        <ErrorState title="History Error" message="Failed to load historical telemetry data." />
      </PageContainer>
    )
  }

  if (!data || data.records.length === 0) {
    return (
      <PageContainer>
        <SectionHeader title="Live Charts" />
        <EmptyState title="No History Found" message="Not enough data points yet to construct charts." />
      </PageContainer>
    )
  }

  // Format data for Recharts (reverse to get chronological order if API returns newest first)
  // Our API returns order by created_at DESC to get latest, so we should reverse it for left-to-right timeline
  const chartData = [...data.records].reverse().map(record => ({
    ...record,
    timeLabel: new Date(record.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  }))

  return (
    <PageContainer>
      <SectionHeader 
        title="Live Charts" 
        description="Continuous time-series visualization of sensor data" 
      />

      <div className="grid gap-6 md:grid-cols-2">
        <ChartContainer title="Temperature History (°C)">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.5} />
              <XAxis dataKey="timeLabel" fontSize={12} tickMargin={10} minTickGap={30} />
              <YAxis fontSize={12} domain={['auto', 'auto']} />
              <Tooltip 
                contentStyle={{ borderRadius: '8px', border: '1px solid var(--border)', backgroundColor: 'var(--card)' }}
                itemStyle={{ color: 'var(--foreground)' }}
              />
              <Line type="monotone" dataKey="temperature" stroke="#ef4444" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartContainer>

        <ChartContainer title="Acceleration X-Axis (g)">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.5} />
              <XAxis dataKey="timeLabel" fontSize={12} tickMargin={10} minTickGap={30} />
              <YAxis fontSize={12} domain={['auto', 'auto']} />
              <Tooltip 
                contentStyle={{ borderRadius: '8px', border: '1px solid var(--border)', backgroundColor: 'var(--card)' }}
                itemStyle={{ color: 'var(--foreground)' }}
              />
              <Line type="monotone" dataKey="acc_x" stroke="#3b82f6" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartContainer>

        <ChartContainer title="Acceleration Y-Axis (g)">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.5} />
              <XAxis dataKey="timeLabel" fontSize={12} tickMargin={10} minTickGap={30} />
              <YAxis fontSize={12} domain={['auto', 'auto']} />
              <Tooltip 
                contentStyle={{ borderRadius: '8px', border: '1px solid var(--border)', backgroundColor: 'var(--card)' }}
                itemStyle={{ color: 'var(--foreground)' }}
              />
              <Line type="monotone" dataKey="acc_y" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartContainer>

        <ChartContainer title="Acceleration Z-Axis (g)">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.5} />
              <XAxis dataKey="timeLabel" fontSize={12} tickMargin={10} minTickGap={30} />
              <YAxis fontSize={12} domain={['auto', 'auto']} />
              <Tooltip 
                contentStyle={{ borderRadius: '8px', border: '1px solid var(--border)', backgroundColor: 'var(--card)' }}
                itemStyle={{ color: 'var(--foreground)' }}
              />
              <Line type="monotone" dataKey="acc_z" stroke="#8b5cf6" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartContainer>
      </div>
    </PageContainer>
  )
}
