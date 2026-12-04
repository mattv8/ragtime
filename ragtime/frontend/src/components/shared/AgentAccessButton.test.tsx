import { render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';

import { AgentAccessButton } from './AgentAccessButton';

it('exposes the supplied action name and dialog relationship', () => {
  render(<AgentAccessButton onClick={vi.fn()} title="Agent access and coding agent setup" />);
  expect(
    screen
      .getByRole('button', { name: 'Agent access and coding agent setup' })
      .getAttribute('aria-haspopup'),
  ).toBe('dialog');
});
