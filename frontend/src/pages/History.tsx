import { useState, useMemo } from "react"
import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { DataTable } from "@/components/shared/DataTable"
import { StatusBadge } from "@/components/shared/StatusBadge"
import { LoadingState, ErrorState, EmptyState } from "@/components/ui/feedback"
import { useTelemetryHistory, usePredictionHistory } from "@/api/hooks"
import { Search, Download, ArrowUpDown, ChevronLeft, ChevronRight } from "lucide-react"

export default function History() {
  const [searchTerm, setSearchTerm] = useState("")
  const [sortField, setSortField] = useState<string>("timestamp")
  const [sortDesc, setSortDesc] = useState(true)
  const [currentPage, setCurrentPage] = useState(1)
  const rowsPerPage = 20

  // Fetch a larger window to allow client side manipulation
  const { data: telemetryData, isLoading: isTelLoading, error: telError } = useTelemetryHistory(200)
  const { data: predictionData, isLoading: isPredLoading, error: predError } = usePredictionHistory(200)

  // Merge datasets
  const mergedData = useMemo(() => {
    if (!telemetryData && !predictionData) return []
    
    const telRecords = telemetryData?.records || []
    const predRecords = predictionData?.records || []
    
    // Group by timestamp to align telemetry and predictions
    const map = new Map<string, any>()
    
    telRecords.forEach(t => {
      const ts = new Date(t.created_at).getTime()
      map.set(ts.toString(), {
        timestamp: ts,
        timeLabel: new Date(ts).toLocaleString(),
        temperature: t.temperature,
        acc_x: t.acc_x,
        acc_y: t.acc_y,
        acc_z: t.acc_z,
        health_state: "N/A",
        hybrid_score: "N/A"
      })
    })
    
    predRecords.forEach(p => {
      const ts = new Date(p.timestamp).getTime()
      const existing = map.get(ts.toString())
      if (existing) {
        existing.health_state = p.health_state
        existing.hybrid_score = p.hybrid_score
      } else {
        map.set(ts.toString(), {
          timestamp: ts,
          timeLabel: new Date(ts).toLocaleString(),
          temperature: "N/A",
          acc_x: "N/A",
          acc_y: "N/A",
          acc_z: "N/A",
          health_state: p.health_state,
          hybrid_score: p.hybrid_score
        })
      }
    })

    return Array.from(map.values())
  }, [telemetryData, predictionData])

  // Filter, sort, and paginate
  const processedData = useMemo(() => {
    let result = [...mergedData]

    // Search
    if (searchTerm) {
      const lower = searchTerm.toLowerCase()
      result = result.filter(row => 
        row.timeLabel.toLowerCase().includes(lower) || 
        row.health_state.toString().toLowerCase().includes(lower)
      )
    }

    // Sort
    result.sort((a, b) => {
      const valA = a[sortField]
      const valB = b[sortField]
      
      if (valA === "N/A" && valB !== "N/A") return sortDesc ? 1 : -1
      if (valA !== "N/A" && valB === "N/A") return sortDesc ? -1 : 1
      
      if (valA < valB) return sortDesc ? 1 : -1
      if (valA > valB) return sortDesc ? -1 : 1
      return 0
    })

    return result
  }, [mergedData, searchTerm, sortField, sortDesc])

  const totalPages = Math.ceil(processedData.length / rowsPerPage)
  const paginatedData = processedData.slice((currentPage - 1) * rowsPerPage, currentPage * rowsPerPage)

  const handleSort = (field: string) => {
    if (sortField === field) {
      setSortDesc(!sortDesc)
    } else {
      setSortField(field)
      setSortDesc(true)
    }
  }

  const exportCSV = () => {
    if (processedData.length === 0) return
    const headers = ["Timestamp", "Temperature", "AccX", "AccY", "AccZ", "HealthState", "HybridScore"]
    const rows = processedData.map(r => 
      [r.timeLabel, r.temperature, r.acc_x, r.acc_y, r.acc_z, r.health_state, r.hybrid_score].join(",")
    )
    const csv = [headers.join(","), ...rows].join("\n")
    const blob = new Blob([csv], { type: "text/csv" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = `aircompressor-history-${new Date().getTime()}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  if (isTelLoading || isPredLoading) {
    return (
      <PageContainer>
        <SectionHeader title="History" />
        <LoadingState title="Loading History" message="Aggregating telemetry and prediction records..." />
      </PageContainer>
    )
  }

  if (telError || predError) {
    return (
      <PageContainer>
        <SectionHeader title="History" />
        <ErrorState title="History Error" message="Failed to fetch history from the cloud API." />
      </PageContainer>
    )
  }

  const formatNumber = (val: any) => typeof val === "number" ? val.toFixed(3) : val

  return (
    <PageContainer>
      <SectionHeader 
        title="History" 
        description="Tabular historical telemetry and predictions export"
      >
        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="absolute left-2.5 top-2 h-4 w-4 text-muted-foreground" />
            <input 
              type="text"
              placeholder="Search..."
              value={searchTerm}
              onChange={(e) => { setSearchTerm(e.target.value); setCurrentPage(1); }}
              className="pl-8 pr-4 py-1.5 h-9 text-sm border rounded-md bg-background focus:outline-none focus:ring-2 focus:ring-ring"
            />
          </div>
          <button 
            onClick={exportCSV}
            className="flex items-center gap-2 h-9 px-3 text-sm font-medium border rounded-md bg-primary text-primary-foreground hover:bg-primary/90"
          >
            <Download className="h-4 w-4" />
            Export CSV
          </button>
        </div>
      </SectionHeader>

      <DataTable>
        <thead className="bg-muted/50 border-b text-muted-foreground">
          <tr>
            {[
              { id: "timestamp", label: "Timestamp" },
              { id: "temperature", label: "Temp (°C)" },
              { id: "acc_x", label: "Acc X (g)" },
              { id: "acc_y", label: "Acc Y (g)" },
              { id: "acc_z", label: "Acc Z (g)" },
              { id: "health_state", label: "Health State" },
              { id: "hybrid_score", label: "Hybrid Score" }
            ].map(col => (
              <th 
                key={col.id} 
                className="px-4 py-3 font-medium cursor-pointer hover:bg-muted/80 transition-colors"
                onClick={() => handleSort(col.id)}
              >
                <div className="flex items-center gap-1">
                  {col.label}
                  {sortField === col.id && <ArrowUpDown className="h-3 w-3" />}
                </div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y">
          {paginatedData.length === 0 ? (
            <tr>
              <td colSpan={7} className="px-4 py-8 text-center text-muted-foreground">
                <EmptyState title="No Records" message="No matching history found." />
              </td>
            </tr>
          ) : (
            paginatedData.map((row) => (
              <tr key={row.timestamp} className="hover:bg-muted/30 transition-colors">
                <td className="px-4 py-3 text-xs whitespace-nowrap">{row.timeLabel}</td>
                <td className="px-4 py-3">{formatNumber(row.temperature)}</td>
                <td className="px-4 py-3">{formatNumber(row.acc_x)}</td>
                <td className="px-4 py-3">{formatNumber(row.acc_y)}</td>
                <td className="px-4 py-3">{formatNumber(row.acc_z)}</td>
                <td className="px-4 py-3">
                  {row.health_state === "N/A" ? "N/A" : <StatusBadge status={row.health_state} className="text-[10px] px-2 py-0.5" />}
                </td>
                <td className="px-4 py-3">{formatNumber(row.hybrid_score)}</td>
              </tr>
            ))
          )}
        </tbody>
      </DataTable>

      {/* Pagination Controls */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between px-2">
          <span className="text-sm text-muted-foreground">
            Showing {(currentPage - 1) * rowsPerPage + 1} to {Math.min(currentPage * rowsPerPage, processedData.length)} of {processedData.length} entries
          </span>
          <div className="flex items-center gap-2">
            <button 
              disabled={currentPage === 1}
              onClick={() => setCurrentPage(p => p - 1)}
              className="p-1 border rounded hover:bg-muted disabled:opacity-50"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="text-sm font-medium">Page {currentPage} of {totalPages}</span>
            <button 
              disabled={currentPage === totalPages}
              onClick={() => setCurrentPage(p => p + 1)}
              className="p-1 border rounded hover:bg-muted disabled:opacity-50"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}
    </PageContainer>
  )
}
