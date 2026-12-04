-- Retrieval store: one row per unique paragraph of the corpus (data/corpus.jsonl).
-- Idempotent: safe to re-run.

SET client_min_messages = warning;  -- no "already exists, skipping" notices on re-runs

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS passages (
    id           text PRIMARY KEY,          -- stable ID, e.g. 'fc-barcelona#35fbfb38' (crates/corpus)
    title        text NOT NULL,
    text         text NOT NULL,
    in_memory    boolean NOT NULL,          -- part of the memory corpus (the main retrieval corpus)
    content_hash text NOT NULL,             -- SHA-256 of the text at load time: detects later edits
    state        text NOT NULL DEFAULT 'indexed'
                 CHECK (state IN ('indexed', 'fresh')),  -- 'fresh' = edited after the memory was trained
    -- No fixed dimension, so the embedding model can change (Qwen3-Embedding 0.6B = 1024,
    -- 4B = 2560, 8B = 4096). All rows must share one model: see index_meta.
    embedding    vector,                    -- of "title\ntext": used by our RAG configurations
    embedding_text_only vector,             -- of the text alone: how the MeMo paper's baselines
                                            -- embedded passages (reproduction only)
    -- Full-text search: title weighted above body. Kept in sync by Postgres.
    tsv          tsvector GENERATED ALWAYS AS (
                     setweight(to_tsvector('english', title), 'A') ||
                     setweight(to_tsvector('english', text), 'B')
                 ) STORED
);

-- Columns added after the first version of this table: upgrade older databases in place.
ALTER TABLE passages ADD COLUMN IF NOT EXISTS embedding_text_only vector;

CREATE INDEX IF NOT EXISTS passages_tsv_idx ON passages USING gin (tsv);
CREATE INDEX IF NOT EXISTS passages_in_memory_idx ON passages (in_memory);
-- No ANN index on `embedding`: at ~12k rows, exact search is fast and has no recall loss.

-- The MeMo paper's RAG baselines searched an index with one entry per (question, paragraph)
-- position, so a paragraph attached to several questions appears several times
-- (5,296 entries for 3,598 unique paragraphs). This table reproduces that index without
-- re-embedding: each entry points to its paragraph, and duplicates share its vector.
CREATE TABLE IF NOT EXISTS paper_index (
    entry_id   text PRIMARY KEY,            -- MeMo's positional ID, e.g. '2hop__13548_13529_para5_chunk0'
    passage_id text NOT NULL REFERENCES passages (id)
);

-- Provenance of what is in the index: embedding model, revision, query instruction, …
CREATE TABLE IF NOT EXISTS index_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);
