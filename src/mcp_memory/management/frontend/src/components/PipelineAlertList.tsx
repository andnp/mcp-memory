import type { PipelineAlert } from '../lib/api';

export function PipelineAlertList({ alerts }: { alerts: PipelineAlert[] }) {
  if (!alerts.length) {
    return null;
  }
  return (
    <ul className="space-y-2 border-b border-border px-4 py-3">
      {alerts.map((alert) => (
        <li key={alert.key} className="text-sm text-text">
          {alert.message}
        </li>
      ))}
    </ul>
  );
}
