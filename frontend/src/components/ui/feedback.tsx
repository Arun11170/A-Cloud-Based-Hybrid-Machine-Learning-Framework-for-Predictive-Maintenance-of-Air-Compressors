import { Loader2, AlertTriangle, Info } from "lucide-react";
import { cn } from "@/lib/utils";

interface FeedbackProps {
  title?: string;
  message?: string;
  className?: string;
}

export function LoadingState({ title = "Loading...", message = "Fetching latest data", className }: FeedbackProps) {
  return (
    <div className={cn("flex flex-col items-center justify-center p-8 text-center", className)}>
      <Loader2 className="h-8 w-8 animate-spin text-primary mb-4" />
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="text-sm text-muted-foreground">{message}</p>
    </div>
  );
}

export function ErrorState({ title = "Error", message = "Failed to load data", className }: FeedbackProps) {
  return (
    <div className={cn("flex flex-col items-center justify-center p-8 text-center text-destructive", className)}>
      <AlertTriangle className="h-8 w-8 mb-4" />
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="text-sm opacity-90">{message}</p>
    </div>
  );
}

export function EmptyState({ title = "No Data", message = "No records found.", className }: FeedbackProps) {
  return (
    <div className={cn("flex flex-col items-center justify-center p-8 text-center text-muted-foreground", className)}>
      <Info className="h-8 w-8 mb-4" />
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="text-sm">{message}</p>
    </div>
  );
}
