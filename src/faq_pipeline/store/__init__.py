"""Пакет ``store``: артефактный layout и Parquet I/O (задача №1 очереди, AGENTS.md §11).

- :mod:`faq_pipeline.store.artifacts` — структура ``artifacts/``
  (raw/stage1..5/embeddings/llm_cache);
- :mod:`faq_pipeline.store.parquet_io` — zstd-parquet, эмбеддинги fixed_size_list<float32>, шарды, checksum.
"""

from faq_pipeline.store.artifacts import PII_DIRS, STAGE_DIRS, ArtifactLayout
from faq_pipeline.store.parquet_io import (
    DEFAULT_COMPRESSION,
    VECTOR_COLUMN,
    append_to_file,
    embedding_dim,
    embeddings_schema,
    file_checksum,
    iter_embeddings,
    make_embeddings_table,
    read_table,
    sharded_path,
    table_from_rows,
    write_embeddings,
    write_table,
)

__all__ = [
    "DEFAULT_COMPRESSION",
    "PII_DIRS",
    "STAGE_DIRS",
    "VECTOR_COLUMN",
    "ArtifactLayout",
    "append_to_file",
    "embedding_dim",
    "embeddings_schema",
    "file_checksum",
    "iter_embeddings",
    "make_embeddings_table",
    "read_table",
    "sharded_path",
    "table_from_rows",
    "write_embeddings",
    "write_table",
]
