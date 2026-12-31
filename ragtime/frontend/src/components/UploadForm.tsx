import { useState, useCallback, useEffect } from 'react';
import { api } from '@/api';
import type { IndexJob, IndexAnalysisResult, OcrMode, OcrProvider, VectorStoreType } from '@/types';
import { DescriptionField } from './DescriptionField';
import { AnalysisStats } from './AnalysisStats';
import { IndexConfigFields } from './IndexConfigFields';
import { SearchModeField, useNewIndexSearch } from './SearchModeField';
import {
  isOcrTargetComplete,
  OcrVectorStoreFields,
  OCR_PROVIDER_LABELS,
} from './OcrVectorStoreFields';
import { FileTypeStatsTable } from './FileTypeStatsTable';
import { SuggestedExclusionsBanner } from './SuggestedExclusionsBanner';
import { WarningsBanner } from './WarningsBanner';
import { FileDropZone } from './shared/FileDropZone';

interface UploadFormProps {
  onJobCreated: () => void;
  onCancel?: () => void;
  onAnalysisStart?: () => void;
  onAnalysisComplete?: () => void;
  /** Called when user wants to navigate to settings */
  onNavigateToSettings?: () => void;
  /** If set, locks vector store type to match existing indexes */
  existingVectorStoreType?: VectorStoreType | null;
  /** Locks the target index name for recovery/re-upload flows. */
  initialName?: string;
}

type StatusType = 'info' | 'success' | 'error' | null;
type WizardStep = 'upload' | 'analyzing' | 'review' | 'indexing';

// Default file patterns to include all files
const DEFAULT_FILE_PATTERNS = '**/*';

/** Extract index name from archive filename (strip extension) */
function getIndexNameFromFile(filename: string): string {
  return filename
    .replace(/\.(zip|tar|tar\.gz|tgz|tar\.bz2|tbz2)$/i, '')
    .replace(/[^a-zA-Z0-9_-]/g, '-')
    .toLowerCase();
}

export function UploadForm({
  onJobCreated,
  onCancel,
  onAnalysisStart,
  onAnalysisComplete,
  onNavigateToSettings,
  existingVectorStoreType,
  initialName,
}: UploadFormProps) {
  const [file, setFile] = useState<File | null>(null);
  const { mode, provider, setChoice, setDefaults, failDefaults, defaults, ready } =
    useNewIndexSearch();
  const [adoptSearch, setAdoptSearch] = useState(false);
  const keepSearch = Boolean(initialName) && !adoptSearch;
  const [indexName, setIndexName] = useState(initialName ?? '');
  const [description, setDescription] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState<{ type: StatusType; message: string }>({
    type: null,
    message: '',
  });

  const [wizardStep, setWizardStep] = useState<WizardStep>('upload');
  const [analysisResult, setAnalysisResult] = useState<IndexAnalysisResult | null>(null);

  const [filePatterns, setFilePatterns] = useState(DEFAULT_FILE_PATTERNS);
  const [excludePatterns, setExcludePatterns] = useState('');
  const [chunkSize, setChunkSize] = useState(1000);
  const [chunkOverlap, setChunkOverlap] = useState(200);
  const [maxFileSizeKb, setMaxFileSizeKb] = useState(500);
  const [ocrMode, setOcrMode] = useState<OcrMode>('disabled');
  const [ocrProvider, setOcrProvider] = useState<OcrProvider | null>(null);
  const [ocrVisionModel, setOcrVisionModel] = useState('');
  // Use existing vector store type if available (locked after first index), otherwise default to 'faiss'
  const [vectorStoreType, setVectorStoreType] = useState<VectorStoreType>(
    existingVectorStoreType ?? 'faiss',
  );
  const [visionOcrAvailable] = useState(true);
  const [defaultOcrProviderLabel, setDefaultOcrProviderLabel] = useState<string | undefined>(
    undefined,
  );
  const [defaultOcrProvider, setDefaultOcrProvider] = useState<OcrProvider | null>(null);
  const [defaultOcrVisionModelLabel, setDefaultOcrVisionModelLabel] = useState<string | undefined>(
    undefined,
  );
  const [exclusionsApplied, setExclusionsApplied] = useState(false);
  const [patternsExpanded, setPatternsExpanded] = useState(false);

  const resetState = useCallback(() => {
    setFile(null);
    setChoice(undefined);
    setAdoptSearch(false);
    setIndexName(initialName ?? '');
    setDescription('');
    setIsLoading(false);
    setProgress(0);
    setStatus({ type: null, message: '' });
    setWizardStep('upload');
    setAnalysisResult(null);
    setFilePatterns(DEFAULT_FILE_PATTERNS);
    setExcludePatterns('');
    setChunkSize(1000);
    setChunkOverlap(200);
    setMaxFileSizeKb(500);
    setOcrMode('disabled');
    setOcrProvider(null);
    setOcrVisionModel('');
    // Reset to existing vector store type or default
    setVectorStoreType(existingVectorStoreType ?? 'faiss');
    setExclusionsApplied(false);
    setPatternsExpanded(false);
  }, [existingVectorStoreType, initialName, setChoice]);

  useEffect(() => {
    let cancelled = false;
    api
      .getSettings()
      .then((response) => {
        if (cancelled) return;
        const settings = response.settings;
        setDefaults(settings);
        if (settings.default_ocr_provider) {
          setDefaultOcrProvider(settings.default_ocr_provider);
          setDefaultOcrProviderLabel(
            OCR_PROVIDER_LABELS[settings.default_ocr_provider] || settings.default_ocr_provider,
          );
        }
        if (settings.default_ocr_vision_model) {
          setDefaultOcrVisionModelLabel(settings.default_ocr_vision_model);
        }
      })
      .catch(() => {
        if (!cancelled) failDefaults();
      });
    return () => {
      cancelled = true;
    };
  }, [defaults.requestKey, failDefaults, setDefaults]);

  const handleFileSelected = useCallback(
    (selectedFile: File) => {
      setFile(selectedFile);
      if (!initialName) {
        setIndexName(getIndexNameFromFile(selectedFile.name));
      }
    },
    [initialName],
  );

  const handleAnalyze = async () => {
    if (!file) {
      setStatus({ type: 'error', message: 'Please select a file first' });
      return;
    }
    if (!isOcrTargetComplete(ocrMode, ocrProvider, ocrVisionModel, defaultOcrProvider)) {
      setStatus({ type: 'error', message: 'Select a vision model for the overridden provider.' });
      return;
    }

    setWizardStep('analyzing');
    setIsLoading(true);
    setStatus({ type: 'info', message: 'Uploading and analyzing archive...' });
    onAnalysisStart?.();

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('file_patterns', filePatterns);
      formData.append('exclude_patterns', excludePatterns);
      formData.append('chunk_size', String(chunkSize));
      formData.append('chunk_overlap', String(chunkOverlap));
      formData.append('max_file_size_kb', String(maxFileSizeKb));
      formData.append('ocr_mode', ocrMode);
      if (ocrMode === 'vision' && ocrProvider) {
        formData.append('ocr_provider', ocrProvider);
      }
      if (ocrMode === 'vision' && ocrVisionModel) {
        formData.append('ocr_vision_model', ocrVisionModel);
      }

      const result = await api.analyzeUpload(formData);
      setAnalysisResult(result);
      setWizardStep('review');
      setStatus({ type: null, message: '' });
    } catch (err) {
      setStatus({
        type: 'error',
        message: `Analysis failed: ${err instanceof Error ? err.message : 'Request failed'}`,
      });
      setWizardStep('upload');
    } finally {
      setIsLoading(false);
      onAnalysisComplete?.();
    }
  };

  const applySuggestedExclusions = () => {
    if (!analysisResult?.suggested_exclusions.length) {
      return;
    }

    const currentExcludes = excludePatterns
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const newExcludes = [...new Set([...currentExcludes, ...analysisResult.suggested_exclusions])];
    setExcludePatterns(newExcludes.join(','));
    setExclusionsApplied(true);
    setPatternsExpanded(true);
  };

  const handleReanalyze = async () => {
    setExclusionsApplied(false);
    setWizardStep('analyzing');
    await handleAnalyze();
  };

  const handleStartIndexing = async () => {
    if (!keepSearch && (!ready || !mode)) return;
    if (!file) {
      setStatus({ type: 'error', message: 'No file selected' });
      return;
    }
    if (!indexName.trim()) {
      setStatus({ type: 'error', message: 'Please enter an index name' });
      return;
    }
    if (!isOcrTargetComplete(ocrMode, ocrProvider, ocrVisionModel, defaultOcrProvider)) {
      setStatus({ type: 'error', message: 'Select a vision model for the overridden provider.' });
      return;
    }

    setWizardStep('indexing');
    setIsLoading(true);
    setStatus({ type: 'info', message: 'Uploading and starting indexing job...' });
    setProgress(30);

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('name', indexName);
      formData.append('description', description);
      formData.append('file_patterns', filePatterns);
      formData.append('exclude_patterns', excludePatterns);
      formData.append('chunk_size', String(chunkSize));
      formData.append('chunk_overlap', String(chunkOverlap));
      formData.append('ocr_mode', ocrMode);
      formData.append('vector_store_type', vectorStoreType);
      if (!keepSearch && mode) formData.append('search_mode', mode);
      if (initialName && adoptSearch) formData.append('adopt_search_settings', 'true');
      if (ocrMode === 'vision' && ocrProvider) {
        formData.append('ocr_provider', ocrProvider);
      }
      if (ocrMode === 'vision' && ocrVisionModel) {
        formData.append('ocr_vision_model', ocrVisionModel);
      }

      const job: IndexJob = await api.uploadAndIndex(formData);
      setProgress(100);
      const successMessage = `Job started - ID: ${job.id} - Status: ${job.status}`;
      resetState();
      setStatus({ type: 'success', message: successMessage });
      onJobCreated();
    } catch (err) {
      setStatus({
        type: 'error',
        message: `Error: ${err instanceof Error ? err.message : 'Upload failed'}`,
      });
      setWizardStep('review');
    } finally {
      setIsLoading(false);
      setTimeout(() => setProgress(0), 2000);
    }
  };

  const handleBack = () => {
    setWizardStep('upload');
    setAnalysisResult(null);
    setStatus({ type: null, message: '' });
    setExclusionsApplied(false);
  };

  const handleCancel = () => {
    resetState();
    onCancel?.();
  };

  const renderIndexConfigurationFields = () => (
    <>
      {initialName && (
        <label
          className="toggle-container"
          style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-sm)' }}
        >
          <input
            type="checkbox"
            style={{ width: 'auto', margin: 0 }}
            checked={adoptSearch}
            disabled={isLoading}
            onChange={(event) => {
              setAdoptSearch(event.target.checked);
              setChoice('text');
            }}
          />
          Change search settings
        </label>
      )}
      <SearchModeField
        id="upload-search-mode"
        defaults={keepSearch ? undefined : defaults}
        mode={keepSearch ? undefined : mode}
        provider={provider}
        onChange={keepSearch ? undefined : setChoice}
        consequence={
          adoptSearch
            ? 'Creating the index replaces the existing index with this archive and search mode.'
            : undefined
        }
        disabled={isLoading}
      />
      <OcrVectorStoreFields
        showVectorStore={!keepSearch && mode === 'hybrid'}
        isLoading={isLoading}
        ocrMode={ocrMode}
        setOcrMode={setOcrMode}
        ocrProvider={ocrProvider}
        setOcrProvider={setOcrProvider}
        ocrVisionModel={ocrVisionModel}
        setOcrVisionModel={setOcrVisionModel}
        visionOcrAvailable={visionOcrAvailable}
        defaultOcrProviderLabel={defaultOcrProviderLabel}
        defaultOcrProvider={defaultOcrProvider}
        defaultOcrVisionModelLabel={defaultOcrVisionModelLabel}
        vectorStoreType={vectorStoreType}
        setVectorStoreType={setVectorStoreType}
        vectorStoreDisabled={!!existingVectorStoreType}
      />

      <details style={{ marginBottom: '16px' }}>
        <summary style={{ cursor: 'pointer', color: 'var(--color-accent)', marginBottom: '8px' }}>
          Advanced Options
        </summary>
        <IndexConfigFields
          isLoading={isLoading}
          filePatterns={filePatterns}
          setFilePatterns={setFilePatterns}
          excludePatterns={excludePatterns}
          setExcludePatterns={setExcludePatterns}
          chunkSize={chunkSize}
          setChunkSize={setChunkSize}
          chunkOverlap={chunkOverlap}
          setChunkOverlap={setChunkOverlap}
          maxFileSizeKb={maxFileSizeKb}
          setMaxFileSizeKb={setMaxFileSizeKb}
        />
      </details>
    </>
  );

  // Upload step - file selection
  if (wizardStep === 'upload' || wizardStep === 'analyzing') {
    return (
      <div>
        {/* File drop area */}
        <div className="form-group">
          <FileDropZone
            file={file}
            accept=".zip,.tar,.tar.gz,.tgz,.tar.bz2,.tbz2,application/gzip,application/x-gzip,application/x-tar,application/zip"
            disabled={isLoading}
            icon="↑"
            prompt={<>Drag &amp; drop an archive file here, or click to browse</>}
            helpText={<>Supported: .zip, .tar, .tar.gz, .tar.bz2</>}
            onFileSelected={handleFileSelected}
          />
        </div>

        {/* Show config options after file is selected */}
        {file && (
          <>
            <p className="field-help" style={{ marginBottom: '16px' }}>
              {initialName
                ? `This archive will rebuild the existing index "${initialName}". Click "Analyze" to preview the index before creating.`
                : 'Index name will be derived from the archive filename. Click "Analyze" to preview the index before creating.'}
            </p>

            {renderIndexConfigurationFields()}

            <div className="wizard-actions">
              {onCancel && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handleCancel}
                  disabled={isLoading}
                >
                  Cancel
                </button>
              )}
              <button
                type="button"
                className="btn"
                onClick={handleAnalyze}
                disabled={isLoading || !file}
              >
                {isLoading ? 'Analyzing...' : 'Analyze Archive'}
              </button>
            </div>
          </>
        )}

        {status.type && <div className={`status-message ${status.type}`}>{status.message}</div>}
      </div>
    );
  }

  // Review step - show analysis results
  if (wizardStep === 'review' && analysisResult) {
    return (
      <div>
        <h4 style={{ marginBottom: '16px' }}>Analysis Results for: {file?.name || 'Unknown'}</h4>

        <WarningsBanner warnings={analysisResult.warnings} />

        <AnalysisStats result={analysisResult} onNavigateToSettings={onNavigateToSettings} />

        {/* Suggested exclusions */}
        <SuggestedExclusionsBanner
          exclusions={analysisResult.suggested_exclusions}
          applied={exclusionsApplied}
          onApply={applySuggestedExclusions}
        />

        {/* File type breakdown */}
        <FileTypeStatsTable
          stats={analysisResult.file_type_stats}
          maxRows={15}
          collapsible={true}
          summaryLabel={`File Type Breakdown (${analysisResult.file_type_stats.length} types)`}
        />

        {/* Advanced options with current patterns */}
        <details open={patternsExpanded} style={{ marginBottom: '16px' }}>
          <summary
            style={{ cursor: 'pointer', color: 'var(--color-accent)', marginBottom: '8px' }}
            onClick={(e) => {
              e.preventDefault();
              setPatternsExpanded(!patternsExpanded);
            }}
          >
            Indexing Configuration
          </summary>

          <div className="form-group">
            <label>Index Display Name *</label>
            <input
              type="text"
              value={indexName}
              onChange={(e) => setIndexName(e.target.value)}
              placeholder="e.g., odoo-17, my-codebase"
            />
          </div>

          <DescriptionField value={description} onChange={setDescription} rows={2} compact />

          {renderIndexConfigurationFields()}
        </details>

        {/* Wizard actions */}
        <div className="wizard-actions">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleBack}
            disabled={isLoading}
          >
            Back
          </button>
          {exclusionsApplied && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleReanalyze}
              disabled={isLoading}
            >
              Re-analyze
            </button>
          )}
          <button
            type="button"
            className="btn"
            onClick={handleStartIndexing}
            disabled={isLoading || !indexName.trim() || (!keepSearch && !ready)}
          >
            {isLoading ? 'Starting...' : 'Create Index'}
          </button>
        </div>

        {progress > 0 && (
          <div className="progress-bar">
            <div className="fill" style={{ width: `${progress}%` }} />
          </div>
        )}

        {status.type && <div className={`status-message ${status.type}`}>{status.message}</div>}
      </div>
    );
  }

  // Fallback
  return (
    <div>
      {status.type && <div className={`status-message ${status.type}`}>{status.message}</div>}
    </div>
  );
}
