import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { PulseOverview } from './PulseOverview';
import type { OverviewResponse } from '../lib/api';

function overviewWithCost(costLastDay: number, unpricedCallsLastDay: number): OverviewResponse {
  return {
    memories: { total: 0 },
    memory_metrics: { total_memory_lines: 0, total_lines_compressed: 0, thought_buffer_entries: 0 },
    token_usage: {
      provider_calls_last_day: 4,
      output_tokens_last_day: 900,
      total_tokens_last_day: 5000,
      cost_last_hour: 0,
      cost_last_day: costLastDay,
      unpriced_calls_last_day: unpricedCallsLastDay,
    },
    tasks: { failed_count: 0 },
    embeddings: { backend: null },
    storage: { sqlite_bytes: 0 },
  } as OverviewResponse;
}

describe('PulseOverview billing cost', () => {
  it('shows the 24h billing units next to the provider token figure', () => {
    render(<PulseOverview overview={overviewWithCost(2.5, 0)} />);

    expect(screen.getByText(/2\.50 billing units/)).toBeInTheDocument();
    expect(screen.queryByText(/partial/)).not.toBeInTheDocument();
  });

  it('marks the cost as partial when some calls had no configured price', () => {
    render(<PulseOverview overview={overviewWithCost(2.5, 3)} />);

    expect(screen.getByText(/partial: 3 unpriced calls/)).toBeInTheDocument();
  });
});
