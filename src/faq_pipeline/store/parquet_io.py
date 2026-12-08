"""Чтение/запись Parquet-артефактов этапов пайплайна (AGENTS.md, раздел 6).

Конвенции (зафиксированы в ТЗ):
- Сжатие ``zstd`` по умолчанию для табличных артефактов.
- Векторные колонки хранятся как ``fixed_size_list<float32>`` (колонка ``vector``),
  сжатие ``zstd`` — дешевле, чем строковый JSON, и DuckDB/pyarrow читают нативно.
- Идемпотентность: перезапись файла в рамках одного ``run_id`` разрешена,
  чужой run не трогаем (каталоги разнесены, см. store.artifacts).
- Для SQL поверх файлов используется DuckDB: ``SELECT * FROM read_parquet('...')``.

Публичный API:
- ``write_table`` / ``read_table`` / ``append_to_file`` — произвольные таблицы pyarrow;
- ``write_embeddings`` / ``iter_embeddings`` — эмбеддинги fixed_size_list<float32>;
- ``sharded_path`` — имена шардов ``name.00001.parquet``;
- ``file_checksum`` — sha256 содержимого (для манифестов/водосток watermark'ов).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

#: Дефолтное сжатие для всех parquet-артефактов (AGENTS.md, раздел 6).
DEFAULT_COMPRESSION = "zstd"

#: Имя колонки-вектора в эмбеддинг-таблицах.
VECTOR_COLUMN = "vector"


def sharded_path(directory: Path | str, name: str, shard_index: int) -> Path:
    """Путь шарда: ``<directory>/<name>.<shard_index:05d>.parquet``."""
    return Path(directory) / f"{name}.{shard_index:05d}.parquet"


def file_checksum(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    """sha256 hexdigest файла (для манифестов и идемпотентной проверки перезаписи)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_table(
    path: Path | str,
    table: pa.Table,
    *,
    compression: str = DEFAULT_COMPRESSION,
    dictionary_columns: Sequence[str] = (),
) -> Path:
    """Атомарно записывает ``pa.Table`` в parquet-файл (zstd по умолчанию).

    Запись идёт во временный файл + ``os.replace``, чтобы при падении
    не остался битый артефакт (частичная запись).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        pq.write_table(
            table,
            tmp,
            compression=compression,
            use_dictionary=list(dictionary_columns) or False,
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def read_table(
    path: Path | str | Sequence[Path | str],
    *,
    columns: Sequence[str] | None = None,
) -> pa.Table:
    """Читает один parquet-файл или список файлов (шарды этапа) в одну таблицу.

    Схема должна быть идентичной во всех файлах — иначе поднимаем ошибку,
    смешивать разносхемные артефакты этапов нельзя.
    """
    paths = _as_path_list(path)
    if not paths:
        return pa.table({})
    if len(paths) == 1:
        return pq.read_table(paths[0], columns=columns)
    schema = pq.read_schema(paths[0])
    for p in paths[1:]:
        if not schemas_compatible(pq.read_schema(p), schema):
            msg = f"inconsistent schemas between parquet shards: {paths[0]} vs {p}"
            raise ValueError(msg)
    tables = [pq.read_table(p, columns=columns) for p in paths]
    if columns is None and any(not schemas_compatible(t.schema, schema) for t in tables):
        tables = [t.cast(schema, safe=False) for t in tables]
    return pa.concat_tables(tables)


def append_to_file(path: Path | str, table: pa.Table) -> Path:
    """Дописывает строки в существующий parquet-файл (для инкрементальных выгрузок raw/stage).

    Схема новой таблицы обязана совпадать со схемой файла; при первом вызове
    (файла нет) просто создаёт его.
    """
    path = Path(path)
    if not path.exists():
        return write_table(path, table)
    existing = pq.read_table(path)
    if not schemas_compatible(existing.schema, table.schema):
        msg = f"schema mismatch appending to {path}: {existing.schema} != {table.schema}"
        raise ValueError(msg)
    return write_table(path, pa.concat_tables([existing, table]))


# ---------------------------------------------------------------------------
# Embeddings: fixed_size_list<float32> (AGENTS.md, раздел 6)
# ---------------------------------------------------------------------------


def embeddings_schema(dim: int, key_field: str = "id") -> pa.Schema:
    """Схема эмбеддинг-таблицы.

    Колонки: ``key_field: string``, ``model: string``,
    ``vector: fixed_size_list<float32>[dim]``.


    Совпадает со схемой записанного файла с точностью до nullability и имени
    дочернего элемента (parquet round-trip их не сохраняет); сравнение файлов
    с этой схемой делайте через :func:`compatible_with_embeddings_schema`.
    """
    return pa.schema(
        [
            pa.field(key_field, pa.string(), nullable=False),
            pa.field("model", pa.string(), nullable=False),
            pa.field(VECTOR_COLUMN, pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


def compatible_with_embeddings_schema(schema: pa.Schema, *, key_field: str = "id") -> bool:
    """True, если схема таблицы — валидная схема эмбеддингов (ключ/model/vector float32 fixed-size)."""
    names = schema.names
    if sorted(names) != sorted([key_field, "model", VECTOR_COLUMN]):
        return False
    vector = schema.field(VECTOR_COLUMN).type
    return (
        pa.types.is_fixed_size_list(vector)
        and pa.types.is_float32(vector.value_type)
        and vector.list_size > 0
        and schema.field(key_field).type.equals(pa.string())
        and schema.field("model").type.equals(pa.string())
    )


def _normalize_type(t: pa.DataType) -> pa.DataType:
    """Рекурсивно приводит тип к каноническому виду (без имён дочерних полей и metadata).

    Parquet round-trip переименовывает дочерний элемент fixed_size_list ('item' -> 'element')
    и сбрасывает nullability, поэтому сравнение схем делаем по нормализованным типам.
    """
    if pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t):
        inner = _normalize_type(t.value_type)
        if pa.types.is_fixed_size_list(t):
            return pa.list_(inner, t.list_size)
        return pa.list_(inner)
    if pa.types.is_struct(t):
        return pa.struct([pa.field(f.name, _normalize_type(f.type)) for f in t])
    return t


def schemas_compatible(a: pa.Schema, b: pa.Schema) -> bool:
    """Сравнение двух схем по полям и нормализованным типам (без nullability/имён дочерних полей).

    Parquet round-trip переименовывает дочерний элемент fixed_size_list ('item' -> 'element')
    и может сбрасывать nullability, поэтому прямое ``schema == schema`` для файлов некорректно.
    """
    if len(a) != len(b) or a.names != b.names:
        return False
    return all(_normalize_type(x.type).equals(_normalize_type(y.type)) for x, y in zip(a, b, strict=True))


def make_embeddings_table(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    model: str,
    key_field: str = "id",
) -> pa.Table:
    """Собирает ``pa.Table`` из id + векторов; проверяет размерность (все векторы одинаковой длины)."""
    if len(ids) != len(vectors):
        msg = f"ids ({len(ids)}) and vectors ({len(vectors)}) length mismatch"
        raise ValueError(msg)
    if not vectors:
        dim = 0
    else:
        dim = len(vectors[0])
        if any(len(v) != dim for v in vectors):
            msg = "all vectors must have the same dimension"
            raise ValueError(msg)
    if dim <= 0:
        msg = "cannot build embeddings table with zero-length vectors"
        raise ValueError(msg)
    flat = pa.array(
        [coord for vec in vectors for coord in vec],
        type=pa.float32(),
    )
    vector_col = pa.FixedSizeListArray.from_arrays(flat, list_size=dim)
    return pa.table(
        {
            key_field: pa.array(list(ids), type=pa.string()),
            "model": pa.array([model] * len(ids), type=pa.string()),
            VECTOR_COLUMN: vector_col,
        }
    )


def write_embeddings(
    path: Path | str,
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    model: str,
    key_field: str = "id",
    compression: str = DEFAULT_COMPRESSION,
) -> Path:
    """Записывает эмбеддинги в parquet (fixed_size_list<float32>, zstd)."""
    table = make_embeddings_table(ids, vectors, model=model, key_field=key_field)
    return write_table(path, table, compression=compression)


def iter_embeddings(
    path: Path | str,
    *,
    batch_size: int = 4096,
) -> Iterator[tuple[list[str], list[list[float]]]]:
    """Потоково читает эмбеддинг-файл батчами ``(ids, vectors)`` без загрузки всего в RAM."""
    parquet_file = pq.ParquetFile(path)
    names = parquet_file.schema_arrow.names
    missing = {"id", VECTOR_COLUMN} - set(names)
    if missing:
        msg = f"not an embeddings file: missing columns {sorted(missing)} in {path}"
        raise ValueError(msg)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=["id", VECTOR_COLUMN]):
        ids = batch.column("id").to_pylist()
        vectors = batch.column(VECTOR_COLUMN).flatten().to_pylist()
        dim = batch.column(VECTOR_COLUMN).type.list_size
        yield ids, [vectors[i : i + dim] for i in range(0, len(vectors), dim)]


def embedding_dim(path: Path | str) -> int:
    """Размерность векторов в эмбеддинг-файле (из схемы, без чтения данных)."""
    field = pq.read_schema(path).field(VECTOR_COLUMN)
    if field is None or not pa.types.is_fixed_size_list(field.type):
        msg = f"{path}: column {VECTOR_COLUMN!r} is not fixed_size_list<float32>"
        raise TypeError(msg)
    return field.type.list_size


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_path_list(path: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(path, (str, Path)):
        return [Path(path)]
    result = [Path(p) for p in path]
    # детерминированный порядок шардов
    return sorted(result)


def table_from_rows(rows: Sequence[Mapping[str, object]]) -> pa.Table:
    """Удобная сборка таблицы из dict-строк (порядок колонок = первый ключевой словарь)."""
    return pa.Table.from_pylist(list(rows))
