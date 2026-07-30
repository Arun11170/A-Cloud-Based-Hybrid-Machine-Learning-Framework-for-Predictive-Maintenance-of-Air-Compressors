import { useState, useEffect } from "react"
import { PageContainer } from "@/components/shared/PageContainer"
import { SectionHeader } from "@/components/shared/SectionHeader"
import { Save, CheckCircle } from "lucide-react"

export default function Settings() {
  const [theme, setTheme] = useState("system")
  const [apiBaseUrl, setApiBaseUrl] = useState("http://localhost:8000/api/v1")
  const [pollingInterval, setPollingInterval] = useState("2000")
  const [autoRefresh, setAutoRefresh] = useState(true)
  const [saved, setSaved] = useState(false)

  // Load from local storage on mount
  useEffect(() => {
    const sTheme = localStorage.getItem("app_theme")
    const sApiUrl = localStorage.getItem("app_api_url")
    const sPolling = localStorage.getItem("app_polling_interval")
    const sAuto = localStorage.getItem("app_auto_refresh")

    if (sTheme) setTheme(sTheme)
    if (sApiUrl) setApiBaseUrl(sApiUrl)
    if (sPolling) setPollingInterval(sPolling)
    if (sAuto !== null) setAutoRefresh(sAuto === "true")
  }, [])

  const handleSave = () => {
    localStorage.setItem("app_theme", theme)
    localStorage.setItem("app_api_url", apiBaseUrl)
    localStorage.setItem("app_polling_interval", pollingInterval)
    localStorage.setItem("app_auto_refresh", autoRefresh.toString())
    
    // Apply theme
    if (theme === "dark" || (theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches)) {
      document.documentElement.classList.add("dark")
    } else {
      document.documentElement.classList.remove("dark")
    }

    setSaved(true)
    setTimeout(() => setSaved(false), 3000)
  }

  return (
    <PageContainer>
      <SectionHeader 
        title="Settings" 
        description="Local dashboard configurations and UI preferences" 
      />

      <div className="max-w-2xl space-y-8">
        <div className="space-y-4">
          <h3 className="text-lg font-semibold border-b pb-2">Appearance</h3>
          <div className="grid gap-2">
            <label className="text-sm font-medium">Theme Selection</label>
            <select 
              value={theme}
              onChange={(e) => setTheme(e.target.value)}
              className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus:outline-none focus:ring-2 focus:ring-ring"
            >
              <option value="light">Light</option>
              <option value="dark">Dark</option>
              <option value="system">System Default</option>
            </select>
          </div>
        </div>

        <div className="space-y-4">
          <h3 className="text-lg font-semibold border-b pb-2">Data & Connectivity</h3>
          
          <div className="grid gap-2">
            <label className="text-sm font-medium">API Base URL</label>
            <input 
              type="text" 
              value={apiBaseUrl}
              onChange={(e) => setApiBaseUrl(e.target.value)}
              className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus:outline-none focus:ring-2 focus:ring-ring"
            />
            <p className="text-xs text-muted-foreground">The HTTP endpoint for the FastAPI backend.</p>
          </div>

          <div className="grid gap-2">
            <label className="text-sm font-medium">Polling Interval (ms)</label>
            <input 
              type="number" 
              value={pollingInterval}
              onChange={(e) => setPollingInterval(e.target.value)}
              step="1000"
              min="1000"
              className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus:outline-none focus:ring-2 focus:ring-ring"
            />
            <p className="text-xs text-muted-foreground">How often the dashboard queries the backend for live data.</p>
          </div>

          <div className="flex items-center justify-between rounded-lg border p-4">
            <div className="space-y-0.5">
              <label className="text-sm font-medium">Auto Refresh</label>
              <p className="text-xs text-muted-foreground">Automatically fetch new data without reloading the page.</p>
            </div>
            <label className="relative inline-flex items-center cursor-pointer">
              <input 
                type="checkbox" 
                checked={autoRefresh} 
                onChange={(e) => setAutoRefresh(e.target.checked)} 
                className="sr-only peer" 
              />
              <div className="w-11 h-6 bg-muted peer-focus:outline-none peer-focus:ring-4 peer-focus:ring-primary/20 rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary"></div>
            </label>
          </div>
        </div>

        <div className="pt-4 flex items-center gap-4">
          <button 
            onClick={handleSave}
            className="flex items-center gap-2 h-10 px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm font-medium hover:bg-primary/90 transition-colors"
          >
            <Save className="h-4 w-4" />
            Save Preferences
          </button>
          
          {saved && (
            <span className="flex items-center gap-1.5 text-sm text-emerald-600 dark:text-emerald-400">
              <CheckCircle className="h-4 w-4" />
              Settings saved locally
            </span>
          )}
        </div>
      </div>
    </PageContainer>
  )
}
