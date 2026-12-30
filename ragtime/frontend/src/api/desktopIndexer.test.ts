import { expect, it, vi } from 'vitest';
import { apiFetch } from './client';
import { DesktopRequestError, refreshDesktopGitSource } from './desktopIndexer';

vi.mock('./client', () => ({ apiFetch: vi.fn() }));

it('preserves the status and safe detail for a rejected desktop request', async () => {
  vi.mocked(apiFetch).mockResolvedValueOnce(
    Response.json({ detail: 'Token required' }, { status: 401 }),
  );
  const error = await refreshDesktopGitSource('repo', {}).catch((reason: unknown) => reason);
  expect(error).toBeInstanceOf(DesktopRequestError);
  expect(error).toMatchObject({
    status: 401,
    message: 'Token required',
    name: 'DesktopRequestError',
  });
});
