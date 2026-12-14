# РћС‡РµСЂРµРґСЊ Р·Р°РґР°С‡

## M0 вЂ” Р¤СѓРЅРґР°РјРµРЅС‚
- [x] F1 store/parquet_io.py + artifacts layout
- [x] F2 pyproject / Dockerfile / compose / .env (Python 3.13, psycopg3, dim=384)
- [x] F3 sql/001_schema_postgres.sql (source + faq)
- [ ] F4 docker compose up -d db, РїСЂРѕРІРµСЂРєР° pgvector Рё С‚Р°Р±Р»РёС†
- [ ] F5 contracts.py + configs/source_mapping.yaml
- [ ] F6 РїР°С‚С‡ artifacts.py: raw/ Рё llm_cache/ вЂ” РіР»РѕР±Р°Р»СЊРЅС‹Рµ

## M1 вЂ” РЎРєРІРѕР·РЅРѕР№ СЃРєРµР»РµС‚ (run_pipeline.py --demo)
- [ ] S1 ingest/synthetic.py -> Р·Р°РіСЂСѓР·РєР° РІ СЃС…РµРјСѓ source
- [ ] S2 ingest/extract.py + sql/extract_calls.sql
- [ ] S3 preprocess/clean.py + PII-С‚РµСЃС‚С‹
- [ ] S4 llm/{base,providers,prompts}.py + mock
- [ ] S5 intents/extract.py
- [ ] S6 cluster/{embed,group}.py
- [ ] S7 analytics/pain.py
- [ ] S8 rag/{corpus,retrieve}.py + РјРёРЅРё-РєРѕСЂРїСѓСЃ РїСЂР°РІРёР»
- [ ] S9 faq/{generate,dedup}.py + critic + confidence
- [ ] S10 store/load.py + search_hybrid
- [ ] S11 report/build.py

## M2 вЂ” РЈРіР»СѓР±Р»РµРЅРёРµ
СЂРµР°Р»СЊРЅС‹Р№ LLM, e5-СЌРјР±РµРґРґРёРЅРіРё, HDBSCAN, golden-set, РјРµС‚СЂРёРєРё

## M3 вЂ” Deliverables
100-200 verified РїР°СЂ, РѕС‚С‡С‘С‚ (С‚РѕРї-10 С‚РµРј, С‚РѕРї-5 Р±РѕР»РµР№, РїСЂРёРјРµСЂС‹, РєРѕРЅС„Р»РёРєС‚С‹), РїСЂРѕРјРїС‚С‹, README