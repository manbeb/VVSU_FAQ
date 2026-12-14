CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS source;
CREATE SCHEMA IF NOT EXISTS faq;

-- SOURCE: РёРјРёС‚Р°С†РёСЏ Р‘Р” РІСѓР·Р° (РІ РїСЂРѕРґРµ read-only, СЃСЋРґР° РіСЂСѓР·РёРј СЃРёРЅС‚РµС‚РёРєСѓ)
CREATE TABLE IF NOT EXISTS source.calls (
    call_id        text PRIMARY KEY,
    started_at     timestamptz NOT NULL,
    duration_sec   int NOT NULL,
    direction      text NOT NULL DEFAULT 'inbound',
    operator_id    text,
    asr_confidence real DEFAULT 1.0,
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS source.call_analytics (
    call_id       text PRIMARY KEY REFERENCES source.calls(call_id) ON DELETE CASCADE,
    is_admissions boolean DEFAULT true,
    sentiment     text,
    resolved      boolean,
    repeat_caller boolean DEFAULT false,
    transfers_cnt int DEFAULT 0,
    llm_score     real,
    summary       text,
    tags          text
);
CREATE TABLE IF NOT EXISTS source.call_transcripts (
    utterance_id text PRIMARY KEY,
    call_id      text NOT NULL REFERENCES source.calls(call_id) ON DELETE CASCADE,
    seq          int NOT NULL,
    speaker      text NOT NULL,
    text         text,
    start_ms     int,
    end_ms       int,
    UNIQUE (call_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_calls_started ON source.calls(started_at);
CREATE INDEX IF NOT EXISTS ix_tr_call ON source.call_transcripts(call_id, seq);

-- FAQ: С†РµР»РµРІР°СЏ Р±Р°Р·Р° Р·РЅР°РЅРёР№
CREATE TABLE IF NOT EXISTS faq.official_doc (
    doc_id         bigserial PRIMARY KEY,
    title          text NOT NULL,
    version        text NOT NULL,
    campaign_year  int NOT NULL,
    effective_from date,
    sha256         text UNIQUE,
    loaded_at      timestamptz DEFAULT now()
);
CREATE TABLE IF NOT EXISTS faq.doc_chunk (
    chunk_id  text PRIMARY KEY,
    doc_id    bigint REFERENCES faq.official_doc(doc_id) ON DELETE CASCADE,
    section   text,
    page      int,
    text      text NOT NULL,
    embedding vector(384),
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('russian', text)) STORED
);
CREATE TABLE IF NOT EXISTS faq.topic (
    topic_id    bigserial PRIMARY KEY,
    label       text UNIQUE NOT NULL,
    description text,
    n_calls     int,
    n_intents   int,
    pain_score  numeric(4,3),
    metrics     jsonb DEFAULT '{}',
    run_id      uuid
);
CREATE TABLE IF NOT EXISTS faq.faq_item (
    faq_id             bigserial PRIMARY KEY,
    topic_id           bigint REFERENCES faq.topic(topic_id),
    question           text NOT NULL,
    question_key       text UNIQUE NOT NULL,
    answer             text NOT NULL,
    question_embedding vector(384),
    confidence_score   numeric(4,3) NOT NULL CHECK (confidence_score BETWEEN 0 AND 1),
    support            int NOT NULL DEFAULT 0,
    status             text NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft','needs_review','verified','published','rejected','archived')),
    conflicts          jsonb DEFAULT '[]',
    evidence           jsonb DEFAULT '{}',
    campaign_year      int,
    rules_version      text,
    created_at         timestamptz DEFAULT now(),
    updated_at         timestamptz DEFAULT now(),
    published_at       timestamptz,
    run_id             uuid,
    tsv                tsvector GENERATED ALWAYS AS
        (to_tsvector('russian', question || ' ' || answer)) STORED
);
CREATE TABLE IF NOT EXISTS faq.faq_source (
    faq_id        bigint REFERENCES faq.faq_item(faq_id) ON DELETE CASCADE,
    call_id       text,
    utterance_ids text[],
    role          text,
    PRIMARY KEY (faq_id, call_id)
);
CREATE TABLE IF NOT EXISTS faq.faq_citation (
    faq_id   bigint REFERENCES faq.faq_item(faq_id) ON DELETE CASCADE,
    chunk_id text REFERENCES faq.doc_chunk(chunk_id),
    PRIMARY KEY (faq_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS faq.faq_review (
    review_id     bigserial PRIMARY KEY,
    faq_id        bigint REFERENCES faq.faq_item(faq_id) ON DELETE CASCADE,
    reviewer      text,
    verdict       text,
    edited_answer text,
    comment       text,
    created_at    timestamptz DEFAULT now()
);
CREATE TABLE IF NOT EXISTS faq.pipeline_run (
    run_id      uuid PRIMARY KEY,
    started_at  timestamptz DEFAULT now(),
    finished_at timestamptz,
    config      jsonb DEFAULT '{}',
    stats       jsonb DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS ix_faq_emb    ON faq.faq_item USING hnsw (question_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS ix_chunk_emb  ON faq.doc_chunk USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS ix_faq_tsv    ON faq.faq_item USING gin (tsv);
CREATE INDEX IF NOT EXISTS ix_chunk_tsv  ON faq.doc_chunk USING gin (tsv);
CREATE INDEX IF NOT EXISTS ix_faq_status ON faq.faq_item (status, topic_id);