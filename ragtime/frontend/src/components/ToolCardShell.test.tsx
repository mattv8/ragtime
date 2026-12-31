import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { ToolCardShell } from './ToolCardShell';

afterEach(cleanup);

it('renders static hosted card content without an edit placeholder', () => {
  const { container } = render(
    <ToolCardShell
      id="hosted-card"
      dataToolSource="hosted"
      dataToolAvailability="offline"
      toolType="postgres"
      title="Database"
      description="Remote data"
      allowWrite
      skillCount={2}
    />,
  );
  expect(screen.getByRole('heading', { name: 'Database' })).toBeTruthy();
  expect(screen.getByText('Remote data')).toBeTruthy();
  expect(screen.getByText('Write eligible')).toBeTruthy();
  expect(screen.getByText('2 skills')).toBeTruthy();
  expect(
    container.querySelector('[data-tool-source="hosted"][data-tool-availability="offline"]'),
  ).toBeTruthy();
  expect(screen.queryByText(/Add description/)).toBeNull();
});
