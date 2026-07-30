import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { DataTable } from "@/components/shared/DataTable"
import { StatusBadge } from "@/components/shared/StatusBadge"
import { LoadingState, ErrorState, EmptyState } from "@/components/ui/feedback"
import { usePredictionHistory } from "@/api/hooks"
import { AlertTriangle } from "lucide-react"

export default function Alerts() {
  const { data: predictionData, isLoading, error } = usePredictionHistory(100)

  if (isLoading) {
    return (
      <PageContainer>
        <SectionHeader title="Alerts" />
        <LoadingState title="Loading Alerts" message="Fetching anomaly history..." />
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer>
        <SectionHeader title="Alerts" />
        <ErrorState title="Alerts Error" message="Failed to fetch prediction history." />
      </PageContainer>
    )
  }

  // Filter only warnings and criticals
  const alerts = predictionData?.records.filter(r => 
    r.health_state === "WARNING" || r.health_state === "CRITICAL"
  ) || []

  const formatNumber = (val: number) => val !== undefined && val !== null ? val.toFixed(4) : "N/A"

  return (
    <PageContainer>
      <SectionHeader 
        title="Alerts" 
        description="Historical log of anomaly events and warnings"
      >
        <div className="flex items-center gap-2 text-sm text-muted-foreground bg-muted/50 px-3 py-1.5 rounded-md">
          <AlertTriangle className="h-4 w-4 text-warning" />
          <span>Showing {alerts.length} events</span>
        </div>
      </SectionHeader>

      <DataTable>
        <thead className="bg-muted/50 border-b text-muted-foreground">
          <tr>
            <th className="px-4 py-3 font-medium text-left">Timestamp</th>
            <th className="px-4 py-3 font-medium text-left">Severity</th>
            <th className="px-4 py-3 font-medium text-left">Hybrid Score</th>
            <th className="px-4 py-3 font-medium text-left">MTSCDS Score</th>
            <th className="px-4 py-3 font-medium text-left">EILOF Score</th>
          </tr>
        </thead>
        <tbody className="divide-y">
          {alerts.length === 0 ? (
            <tr>
              <td colSpan={5} className="px-4 py-8 text-center">
                <EmptyState title="No Alerts" message="System has been operating normally." />
              </td>
            </tr>
          ) : (
            alerts.map((row, index) => (
              <tr key={row.id || index} className="hover:bg-muted/30 transition-colors">
                <td className="px-4 py-3 text-xs whitespace-nowrap">
                  {new Date(row.timestamp).toLocaleString()}
                </td>
                <td className="px-4 py-3">
                  <StatusBadge status={row.health_state} />
                </td>
                <td className="px-4 py-3">{formatNumber(row.hybrid_score)}</td>
                <td className="px-4 py-3">{formatNumber(row.mtscid_score)}</td>
                <td className="px-4 py-3">{formatNumber(row.eilof_score)}</td>
              </tr>
            ))
          )}
        </tbody>
      </DataTable>
    </PageContainer>
  )
}
