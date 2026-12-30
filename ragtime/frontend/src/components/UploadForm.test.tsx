import { StrictMode } from 'react';
import { act, cleanup, render, screen } from '@testing-library/react';
import { deferred } from '@/testHelpers/deferred';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { IndexAnalysisResult } from '@/types';
import { UploadForm } from './UploadForm';

const apiMock = vi.hoisted(() => ({
  getSettings: vi.fn(),
  getVisionModels: vi.fn(),
  analyzeUpload: vi.fn(),
  uploadAndIndex: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

vi.mock('./shared/FileDropZone', () => ({
  FileDropZone: ({ onFileSelected }: { onFileSelected: (file: File) => void }) => (
    <button
      type="button"
      onClick={() => onFileSelected(new File(['x'], 'my-archive.zip', { type: 'application/zip' }))}
    >
      Select archive
    </button>
  ),
}));

vi.mock('./DescriptionField', () => ({ DescriptionField: () => null }));
vi.mock('./AnalysisStats', () => ({ AnalysisStats: () => null }));
vi.mock('./IndexConfigFields', () => ({ IndexConfigFields: () => null }));
vi.mock('./FileTypeStatsTable', () => ({ FileTypeStatsTable: () => null }));
vi.mock('./SuggestedExclusionsBanner', () => ({ SuggestedExclusionsBanner: () => null }));
vi.mock('./WarningsBanner', () => ({ WarningsBanner: () => null }));

const analysisResult = {
  warnings: [],
  suggested_exclusions: [],
  file_type_stats: [],
} as unknown as IndexAnalysisResult;

async function selectAndAnalyzeArchive(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: 'Select archive' }));
  await user.click(screen.getByRole('button', { name: 'Analyze Archive' }));
}

beforeEach(() => {
  apiMock.getSettings.mockResolvedValue({
    settings: { search_mode: 'hybrid', embedding_provider: 'builtin' },
  });
  apiMock.analyzeUpload.mockResolvedValue(analysisResult);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('UploadForm', () => {
  it('blocks unknown providers and retries failed defaults before creating an upload', async () => {
    const user = userEvent.setup();
    apiMock.getSettings
      .mockRejectedValueOnce(new Error('private error'))
      .mockResolvedValueOnce({ settings: { search_mode: 'hybrid' } });
    render(<UploadForm onJobCreated={vi.fn()} />);
    await selectAndAnalyzeArchive(user);
    const create = screen.getByRole('button', { name: 'Create Index' }) as HTMLButtonElement;
    expect(create.disabled).toBe(true);
    expect(screen.queryByText(/private error/)).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Retry search settings' }));
    expect(create.disabled).toBe(true);
    await user.click(screen.getByRole('button', { name: 'Retry search settings' }));
    expect(create.disabled).toBe(false);
    expect(document.activeElement).toBe(screen.getByLabelText('Search mode'));
    expect((screen.getByLabelText('Search mode') as HTMLSelectElement).value).toBe('hybrid');
  });

  it('ignores a stale settings read superseded by a second mount effect', async () => {
    const user = userEvent.setup();
    const first = deferred<unknown>();
    apiMock.getSettings
      .mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce({ settings: { search_mode: 'text', embedding_provider: 'builtin' } });
    render(
      <StrictMode>
        <UploadForm onJobCreated={vi.fn()} />
      </StrictMode>,
    );
    await selectAndAnalyzeArchive(user);
    await act(async () =>
      first.resolve({ settings: { search_mode: 'hybrid', embedding_provider: 'openai' } }),
    );
    expect((screen.getByLabelText('Search mode') as HTMLSelectElement).value).toBe('text');
  });

  it('adopts new search settings on recovery only after an explicit choice', async () => {
    const user = userEvent.setup();
    apiMock.uploadAndIndex.mockResolvedValue({ id: 'job', status: 'pending' });
    render(<UploadForm initialName="archive" onJobCreated={vi.fn()} />);
    await selectAndAnalyzeArchive(user);
    await user.click(await screen.findByLabelText('Change search settings'));
    await user.selectOptions(screen.getByLabelText('Search mode'), 'text');
    await user.click(screen.getByRole('button', { name: 'Create Index' }));
    const data: FormData = apiMock.uploadAndIndex.mock.calls[0][0];
    expect(data.get('search_mode')).toBe('text');
    expect(data.get('adopt_search_settings')).toBe('true');
  });

  it('uses the new index default, preserves overrides through analysis and sends the chosen mode', async () => {
    const user = userEvent.setup();
    apiMock.getSettings.mockResolvedValue({
      settings: { search_mode: 'text', embedding_provider: 'builtin' },
    });
    apiMock.uploadAndIndex.mockResolvedValue({ id: 'j1', status: 'pending' });
    render(<UploadForm onJobCreated={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: 'Select archive' }));
    const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
    expect(mode.value).toBe('text');
    expect(screen.queryByLabelText('Vector Store')).toBeNull();
    await user.selectOptions(mode, 'hybrid');
    await user.selectOptions(screen.getByLabelText('Vector Store'), 'pgvector');
    await user.click(screen.getByRole('button', { name: 'Analyze Archive' }));
    await user.click(await screen.findByRole('button', { name: 'Create Index' }));
    const data: FormData = apiMock.uploadAndIndex.mock.calls[0][0];
    expect(data.get('search_mode')).toBe('hybrid');
    expect(data.get('vector_store_type')).toBe('pgvector');
  });

  it('keeps the recovery target name after file selection', async () => {
    const user = userEvent.setup();

    render(<UploadForm onJobCreated={vi.fn()} initialName="odev_proj" />);
    await selectAndAnalyzeArchive(user);

    expect(
      ((await screen.findByPlaceholderText('e.g., odoo-17, my-codebase')) as HTMLInputElement)
        .value,
    ).toBe('odev_proj');
  });

  it('derives the index name from the filename without initialName', async () => {
    const user = userEvent.setup();

    render(<UploadForm onJobCreated={vi.fn()} />);
    await selectAndAnalyzeArchive(user);

    expect(
      ((await screen.findByPlaceholderText('e.g., odoo-17, my-codebase')) as HTMLInputElement)
        .value,
    ).toBe('my-archive');
  });

  it('preserves the recovery target name after indexing resets the form', async () => {
    const user = userEvent.setup();
    apiMock.uploadAndIndex.mockResolvedValue({ id: 'j1', status: 'pending' });

    render(<UploadForm onJobCreated={vi.fn()} initialName="odev_proj" />);
    await selectAndAnalyzeArchive(user);
    await user.click(screen.getByRole('button', { name: 'Create Index' }));
    expect(apiMock.uploadAndIndex.mock.calls[0][0].has('search_mode')).toBe(false);
    await selectAndAnalyzeArchive(user);

    expect(
      ((await screen.findByPlaceholderText('e.g., odoo-17, my-codebase')) as HTMLInputElement)
        .value,
    ).toBe('odev_proj');
  });
});
