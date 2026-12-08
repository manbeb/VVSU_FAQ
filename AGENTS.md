# AGENTS.md — контекст и правила для coding-агента

## 0. Статус
Каркас и решения зафиксированы. Пайплайн ещё НЕ прогонялся. Источник истины — этот файл и docs/, не чат.

## 1. Задача (docs/TASK.md)
Пайплайн автогенерации FAQ базы знаний приёмной комиссии вуза из speech analytics.
Этапы: (1) выгрузка транскрибаций SQL + чистка/PII/роли; (2) LLM-интенты + кластеризация + боли;
(3) FAQ через LLM+RAG с верификацией по официальным правилам; (4) БД + эмбеддинги + семантический поиск.
Сдаваемое: модульный код в git, промпты, БД со 100–200 парами, отчёт (top-10 тем, top-5 болей, примеры).

## 2. Архитектура (зафиксирована)
ДВА КОНТУРА: звонки → вопросы/частоты/боли; официальные правила → ЕДИНСТВЕННЫЙ источник ответов.
Реплики оператора = гипотеза + сигнал конфликта, НЕ истина.
Поток: extract → clean/PII → intents(LLM JSON) → embed+cluster → pain → RAG(rules)+critic → confidence → dedup → Postgres/pgvector → search+report.

## 3. Жёсткие инварианты
- PII-редакция ДО любого LLM и ДО записи артефактов.
- Каждый LLM-выход = JSON-контракт + валидация ссылок utterance_id; невалид → retry → dead-letter, не ронять пайплайн.
- answer только с citations из doc_chunk; нет цитат → не публикуем.
- conflicts → cap confidence 0.40 + needs_review.
- Идемпотентность: run_id, watermark, disk-cache LLM, upsert по question_key.
- Статусы: draft/needs_review/verified/published/rejected/archived.
- rejected не удалять → реестр пробелов документации (missing_evidence).
- Новая rules_version → старые FAQ в needs_review.

## 4. Формулы (фиксированы)
confidence = .40*grounding + .25*retrieval_top3 + .20*support + .15*operator_agreement
  grounding = faithfulness * (1 if cited else 0); support = min(1, log1p(n_calls)/log1p(20))
  caps: conflicts→0.40; no citations→0.30; thresholds: publish≥0.80, review≥0.55
pain = .35*freq + .20*op_len + .15*unresolved + .15*repeat + .10*aht + .05*neg (min-max по кластерам)
dedup: cosine > 0.90 → merge, support суммируется.

## 5. Стек и окружение
docker compose: db=pgvector/pgvector:pg17; app=python:3.12-slim (sleep infinity, код томом);
ollama (profile local-llm); adminer (profile ui). DSN: внутри app @db, с хоста localhost:5432/5433.
initdb sql выполняется только при пустом томе; миграции — отдельно.
Эмбеддинги: prod multilingual-e5/bge-m3 (768); offline fallback tfidf char_wb(3,5)+SVD(256).
Кластеризация: kmeans k=8..22 по silhouette; hdbscan min_cluster_size=6 (шум=-1).
RAG: hybrid BM25+vector RRF k=6; critic независим от генератора.
LLM: provider mock|openai_compatible (httpx, JSON mode, disk cache).

## 6. Хранение
Postgres+pgvector = изменяемое состояние и поиск (HNSW, FTS ru, hybrid RRF).
Parquet = иммутабельные артефакты этапов (zstd; эмбеддинги fixed_size_list<float32>); DuckDB для SQL по файлам.
artifacts/: raw(PII, НЕ в git), stage1..stage5, embeddings, llm_cache.
.gitignore: artifacts/, .env, .venv, __pycache__, *.pyc.

## 7. Контракт FAQ
{topic, question, answer, source_call_ids[], confidence_score, citations[], evidence{},
 status, conflicts[], cluster_id, support}

## 8. Приёмка
verified пар 100–200; покрытие интентов ≥80%; silhouette ≥0.25; faithfulness ≥0.95 и 0 фактов без цитат;
hit@3 ≥0.90 на 50 перефразировках; PII=0; отчёт top-10/top-5/примеры/конфликты.

## 9. Правила работы агента
- Менять можно: src/**, tests/**, scripts/**. ЗАМОРОЖЕНО без явного OK: contracts.py,
  sql/001_schema_postgres.sql, AGENTS.md, docker-compose.yml, requirements.txt, configs/.
- Одна задача = одна ветка feat/<task> = один модуль + тесты. Чужие модули не трогать.
- Перед коммитом: pytest + ruff. Коммиты маленькие и осмысленные.
- Не коммитить данные/артефакты/.env/PII. Синтетика детерминирована (seed=42).
- Схему БД заказчика не выдумывать: маппинг в configs/source_mapping.yaml, вопросы → docs/OPEN_QUESTIONS.md.
- Демо-режим обязателен: mock LLM + tfidf-svd + sqlite fallback.

## 10. Открытые вопросы (не блокируют демо)
Реальная схема/доступ к БД; LLM endpoint/on-prem; источник правил PDF; CREATE EXTENSION vector; объём звонков.

## 11. Очередь задач
1 store/parquet_io.py + artifacts layout — **DONE** (feat/parquet-io, tests/test_artifacts.py, tests/test_parquet_io.py)
2 ingest/synthetic.py (600 звонков, ~15 тем, PII/шум/устаревшие ответы операторов)
3 preprocess/clean.py + PII-тесты
4 llm/{base,providers,prompts}.py + mock
5 intents/extract.py
6 cluster/{embed,group}.py
7 analytics/pain.py
8 rag/{corpus,retrieve}.py + мини-корпус правил
9 faq/{generate,dedup}.py + critic
10 store/load.py + search_hybrid
11 report/build.py + scripts/run_pipeline.py --demo
