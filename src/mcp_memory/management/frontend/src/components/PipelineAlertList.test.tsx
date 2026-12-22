import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { PipelineAlertList } from './PipelineAlertList';

describe('PipelineAlertList', () => {
  it('renders nothing while no pipeline alert is active', () => {
    const { container } = render(<PipelineAlertList alerts={[]} />);

    expect(container).toBeEmptyDOMElement();
  });

  it('lists every active alert with the facts in its message', () => {
    render(
      <PipelineAlertList
        alerts={[
          {
            key: 'thought_claim_loop',
            message: '2 pending thought(s) claimed more than 3 times; highest claim count is 5',
          },
          {
            key: 'recurring_task_missing:memory-curator',
            message: 'memory-curator has no pending or running run since 2026-12-22 10:00 UTC',
          },
        ]}
      />,
    );

    expect(screen.getByText('2 pending thought(s) claimed more than 3 times; highest claim count is 5')).toBeInTheDocument();
    expect(screen.getByText('memory-curator has no pending or running run since 2026-12-22 10:00 UTC')).toBeInTheDocument();
  });
});
