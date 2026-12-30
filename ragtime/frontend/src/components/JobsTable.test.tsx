import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { JobsTable } from './JobsTable';
import { api } from '@/api';
import type { IndexJob, PdmIndexJob } from '@/types';
import { indexProgress } from '@/utils/solidworksPdmAccess';

vi.mock('@/api', () => ({
  api: {
    cancelJob: vi.fn(),
    retryJob: vi.fn(),
    cancelUserSpaceCodeIndexJob: vi.fn(),
    retryFilesystemJob: vi.fn(),
    retrySchemaJob: vi.fn(),
    retryPdmJob: vi.fn(),
  },
}));

vi.mock('@/hooks/useIndexResourceStatus', () => ({
  useIndexResourceStatus: () => ({
    stale: false,
    data: {
      jobs: [{ job_id: 'job-waiting', state: 'waiting', reason: 'memory_headroom' }],
    },
  }),
}));

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe('JobsTable', () => {
  it('uses shared PDM progress including unchanged documents', () => {
    const job: PdmIndexJob = {
      id: 'pdm-job',
      tool_config_id: 'pdm',
      status: 'indexing',
      index_name: 'Vault',
      progress_percent: 0,
      total_documents: 3,
      processed_documents: 1,
      skipped_documents: 1,
      total_chunks: 0,
      processed_chunks: 0,
      error_message: null,
      cancel_requested: false,
      created_at: '2026-07-15T12:00:00Z',
      started_at: null,
      completed_at: null,
    };
    const progress = indexProgress(job);
    const { container } = render(
      <JobsTable jobs={[]} pdmJobs={[job]} loading={false} error={null} />,
    );
    expect(container.querySelector('.progress-fill')?.getAttribute('style')).toContain(
      `width: ${progress.percent}%`,
    );
    expect(screen.getByText('Indexing: 2 of 3 documents (1 unchanged)')).toBeTruthy();
  });

  it('formats PDM document and unchanged counts with locale separators', () => {
    const job: PdmIndexJob = {
      id: 'pdm-large',
      tool_config_id: 'pdm',
      status: 'indexing',
      index_name: 'Vault',
      progress_percent: 0,
      total_documents: 5000,
      processed_documents: 1500,
      skipped_documents: 1000,
      total_chunks: 0,
      processed_chunks: 0,
      error_message: null,
      cancel_requested: false,
      created_at: '2026-07-15T12:00:00Z',
      started_at: null,
      completed_at: null,
    };
    render(<JobsTable jobs={[]} pdmJobs={[job]} loading={false} error={null} />);
    expect(
      screen.getByText(
        `Indexing: ${(2500).toLocaleString()} of ${(5000).toLocaleString()} documents (${(1000).toLocaleString()} unchanged)`,
      ),
    ).toBeTruthy();
  });
  it('uses the persisted chunking phase with document-unit stats for document jobs', () => {
    const job: IndexJob = {
      id: 'job-1',
      name: 'Large upload',
      status: 'processing',
      phase: 'chunking',
      progress_percent: 34,
      total_files: 528,
      processed_files: 528,
      total_chunks: 1573,
      processed_chunks: 300,
      error_message: 'Chunking documents...',
      created_at: '2026-07-15T12:00:00Z',
      started_at: '2026-07-15T12:00:10Z',
      completed_at: null,
    };

    const { container } = render(<JobsTable jobs={[job]} loading={false} error={null} />);

    expect(screen.getByText('Chunking')).toBeTruthy();
    expect(screen.getByText('300/1,573 documents')).toBeTruthy();
    expect(container.querySelector('.progress-fill')?.getAttribute('style')).toContain(
      'width: 34%',
    );
  });

  it('does not let a chunking status message override a persisted embedding phase', () => {
    const job: IndexJob = {
      id: 'job-2',
      name: 'Git repo',
      status: 'processing',
      phase: 'embedding',
      progress_percent: 81,
      total_files: 528,
      processed_files: 528,
      total_chunks: 1573,
      processed_chunks: 300,
      error_message: 'Chunking documents...',
      created_at: '2026-07-15T12:00:00Z',
      started_at: '2026-07-15T12:00:10Z',
      completed_at: null,
    };

    render(<JobsTable jobs={[job]} loading={false} error={null} />);

    expect(screen.getByText('Embedding')).toBeTruthy();
    expect(screen.getByText('300/1,573 chunks')).toBeTruthy();
    expect(screen.queryByText('300/1,573 documents')).toBeNull();
  });

  it('adds a resource wait explanation without replacing the persisted phase', () => {
    const job: IndexJob = {
      id: 'job-waiting',
      name: 'Git repo',
      status: 'processing',
      phase: 'embedding',
      progress_percent: 81,
      total_files: 1,
      processed_files: 1,
      total_chunks: 2,
      processed_chunks: 1,
      error_message: null,
      created_at: '2026-07-15T12:00:00Z',
      started_at: '2026-07-15T12:00:10Z',
      completed_at: null,
    };
    render(<JobsTable jobs={[job]} loading={false} error={null} />);
    expect(screen.getByText('Embedding')).toBeTruthy();
    expect(screen.getByText('Waiting for memory headroom')).toBeTruthy();
  });

  it('keeps a completed job visible as warned and opens its bound warning details', async () => {
    const user = userEvent.setup();
    const job: IndexJob = {
      id: 'job-warned',
      name: 'Monthly report',
      status: 'completed',
      phase: 'completed',
      progress_percent: 100,
      total_files: 1,
      processed_files: 1,
      total_chunks: 12,
      processed_chunks: 12,
      error_message: null,
      created_at: '2026-07-15T12:00:00Z',
      started_at: '2026-07-15T12:00:10Z',
      completed_at: '2026-07-15T12:01:00Z',
      warnings: {
        count: 2,
        items: [{ source: 'reports/multi-page.pdf', category: 'timeout' }],
      },
    };

    render(<JobsTable jobs={[job]} loading={false} error={null} />);

    const warningButton = screen.getByRole('button', {
      name: 'Completed with warnings: Monthly report. View 2 sources.',
    });
    expect(warningButton).toBeTruthy();
    expect(screen.queryByText('1 files, 12 chunks')).toBeNull();

    await user.click(warningButton);

    const dialog = screen.getByRole('dialog', { name: 'Job warnings' });
    expect(dialog).toBeTruthy();
    expect(screen.getByText('reports/multi-page.pdf')).toBeTruthy();
    expect(screen.getByText('OCR did not finish before the time limit.')).toBeTruthy();
    expect(screen.queryByText(/OCR pages skipped/i)).toBeNull();
  });

  it('keeps warning detail classification and focus correct as a job changes or disappears', async () => {
    const user = userEvent.setup();
    const activeJob: IndexJob = {
      id: 'job-transition',
      name: 'Source index',
      status: 'processing',
      phase: 'embedding',
      progress_percent: 50,
      total_files: 1,
      processed_files: 1,
      total_chunks: 4,
      processed_chunks: 2,
      error_message: 'Embedding',
      created_at: '2026-07-15T12:00:00Z',
      started_at: '2026-07-15T12:00:10Z',
      completed_at: null,
      warnings: { count: 1, items: [{ source: 'manual.pdf', category: 'unknown' }] },
    };
    const { rerender } = render(<JobsTable jobs={[activeJob]} loading={false} error={null} />);

    await user.click(screen.getByRole('button', { name: '1 source skipped so far' }));
    expect(screen.getByRole('dialog', { name: 'Job warnings' })).toBeTruthy();
    expect(screen.queryByText('Error Message')).toBeNull();
    expect(screen.getByText('This source could not be processed.')).toBeTruthy();

    rerender(
      <JobsTable
        jobs={[
          {
            ...activeJob,
            status: 'completed',
            phase: 'completed',
            completed_at: '2026-07-15T12:01:00Z',
          },
        ]}
        loading={false}
        error={null}
      />,
    );
    await user.click(screen.getByRole('button', { name: 'Close job details' }));
    expect(document.activeElement).toBe(
      screen.getByRole('button', { name: 'Completed with warnings: Source index. View 1 source.' }),
    );

    await user.click(
      screen.getByRole('button', { name: 'Completed with warnings: Source index. View 1 source.' }),
    );
    rerender(<JobsTable jobs={[]} loading={false} error={null} />);
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByRole('heading', { name: 'Indexing Jobs' })),
    );
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('keeps retry guidance visible until the next confirmed retry', async () => {
    vi.useFakeTimers();
    vi.mocked(api.retryPdmJob)
      .mockRejectedValueOnce(new Error('Choose a full rebuild.'))
      .mockResolvedValueOnce({} as PdmIndexJob);
    const job: PdmIndexJob = {
      id: 'pdm-failed',
      tool_config_id: 'pdm',
      status: 'failed',
      index_name: 'Vault',
      progress_percent: 0,
      total_documents: 0,
      processed_documents: 0,
      skipped_documents: 0,
      total_chunks: 0,
      processed_chunks: 0,
      error_message: null,
      cancel_requested: false,
      created_at: '2026-07-15T12:00:00Z',
      started_at: null,
      completed_at: null,
    };
    render(<JobsTable jobs={[]} pdmJobs={[job]} loading={false} error={null} />);
    const confirmRetry = async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Confirm' })));
    };

    await confirmRetry();
    act(() => vi.advanceTimersByTime(60_000));
    expect(screen.getByText('Choose a full rebuild.')).toBeTruthy();
    expect(api.retryPdmJob).toHaveBeenCalledTimes(1);

    await confirmRetry();
    expect(screen.queryByText('Choose a full rebuild.')).toBeNull();
    expect(api.retryPdmJob).toHaveBeenCalledTimes(2);
  });
});
