import { Badge } from "@/components/ui/badge";

export type StatusType = "HEALTHY" | "WARNING" | "CRITICAL" | "ONLINE" | "OFFLINE" | "UNKNOWN";

interface StatusBadgeProps {
  status: StatusType | string;
  className?: string;
}

export function StatusBadge({ status, className }: StatusBadgeProps) {
  let variant: "default" | "secondary" | "destructive" | "outline" | "success" | "warning" = "default";
  const label = status?.toUpperCase() || "UNKNOWN";

  switch (label) {
    case "HEALTHY":
    case "ONLINE":
      variant = "success";
      break;
    case "WARNING":
      variant = "warning";
      break;
    case "CRITICAL":
    case "OFFLINE":
    case "ERROR":
      variant = "destructive";
      break;
    case "UNKNOWN":
    case "N/A":
      variant = "outline";
      break;
    default:
      variant = "secondary";
  }

  return (
    <Badge variant={variant} className={className}>
      {label}
    </Badge>
  );
}
