-- Defaults only: preserve existing provider, model and dimension bindings.
ALTER TABLE app_settings
    ADD COLUMN IF NOT EXISTS search_mode TEXT NOT NULL DEFAULT 'hybrid',
    ALTER COLUMN embedding_provider SET DEFAULT 'builtin',
    ALTER COLUMN embedding_model SET DEFAULT 'bge-small-en-v1.5';

ALTER TABLE filesystem_index_jobs ADD COLUMN IF NOT EXISTS search_intent JSONB;
ALTER TABLE schema_index_jobs ADD COLUMN IF NOT EXISTS search_intent JSONB;
ALTER TABLE pdm_index_jobs ADD COLUMN IF NOT EXISTS search_intent JSONB;

CREATE TABLE IF NOT EXISTS native_search_scopes (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    index_id TEXT NOT NULL,
    generation TEXT,
    policy JSONB,
    pending_generation TEXT,
    pending_policy JSONB,
    rebuild BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (source, index_id),
    CHECK ((generation IS NULL) = (policy IS NULL)),
    CHECK ((pending_generation IS NULL) = (pending_policy IS NULL))
);

-- A staged file shadows a whole path at publication, never individual chunks.
CREATE TABLE IF NOT EXISTS native_search_files (
    id BIGSERIAL PRIMARY KEY,
    scope_id BIGINT NOT NULL REFERENCES native_search_scopes(id) ON DELETE CASCADE ON UPDATE CASCADE,
    path TEXT NOT NULL,
    staged BOOLEAN NOT NULL,
    removed BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (scope_id, staged, path),
    CHECK (staged OR NOT removed)
);

CREATE TABLE IF NOT EXISTS native_search_records (
    file_id BIGINT NOT NULL REFERENCES native_search_files(id) ON DELETE CASCADE ON UPDATE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    content TEXT NOT NULL,
    start_line INTEGER CHECK (start_line > 0),
    end_line INTEGER CHECK (end_line > 0 AND end_line >= start_line),
    identifiers TEXT[] NOT NULL,
    exact_terms TEXT[] NOT NULL,
    -- Ranking hint only. Raw corpus loaders may omit it.
    primary_terms TEXT[],
    metadata JSONB NOT NULL,
    body TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    structure TSVECTOR GENERATED ALWAYS AS (
        jsonb_to_tsvector('simple', coalesce(metadata->'structure', '{}'::jsonb), '["string"]'::jsonb)
    ) STORED,
    embedding vector(384),
    PRIMARY KEY (file_id, ordinal)
);

CREATE INDEX IF NOT EXISTS native_search_exact_idx ON native_search_records USING GIN (exact_terms);
CREATE INDEX IF NOT EXISTS native_search_body_idx ON native_search_records USING GIN (body);
CREATE INDEX IF NOT EXISTS native_search_structure_idx ON native_search_records USING GIN (structure);
CREATE INDEX IF NOT EXISTS native_search_missing_idx ON native_search_records (file_id, ordinal) WHERE embedding IS NULL;
CREATE INDEX IF NOT EXISTS native_search_embedded_idx ON native_search_records (file_id) WHERE embedding IS NOT NULL;
