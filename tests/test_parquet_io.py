"""Тесты Parquet I/O (store.parquet_io)."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from faq_pipeline.store.artifacts import ArtifactLayout
from faq_pipeline.store.parquet_io import (
    DEFAULT_COMPRESSION,
    append_to_file,
    compatible_with_embeddings_schema,
    embedding_dim,
    embeddings_schema,
    file_checksum,
    iter_embeddings,
    make_embeddings_table,
    read_table,
    schemas_compatible,
    sharded_path,
    table_from_rows,
    write_embeddings,
    write_table,
)


def sample_table(n: int = 5) -> pa.Table:
    return pa.table(
        {
            "call_id": [f"c{i}" for i in range(n)],
            "turn": list(range(n)),
            "text": ["привет, подскажите про общежитие"] * n,
        }
    )


def test_roundtrip_and_zstd(tmp_path) -> None:
    path = tmp_path / "stage1" / "utterances.parquet"
    t = sample_table()
    write_table(path, t)
    back = read_table(path)
    assert back.equals(t)
    assert DEFAULT_COMPRESSION == "zstd"
    md = pq.ParquetFile(path).metadata
    compressions = {
        md.row_group(i).column(j).compression
        for i in range(md.num_row_groups)
        for j in range(md.num_columns)
    }
    assert compressions == {"ZSTD"}


def test_write_is_atomic_no_tmp_leftover(tmp_path) -> None:
    path = tmp_path / "t.parquet"
    write_table(path, sample_table())
    assert path.exists()
    assert not (tmp_path / "t.parquet.tmp").exists()


def test_append_creates_then_extends(tmp_path) -> None:
    path = tmp_path / "inc.parquet"
    append_to_file(path, sample_table(2))
    append_to_file(path, sample_table(2))
    assert read_table(path).num_rows == 4


def test_append_schema_mismatch_raises(tmp_path) -> None:
    path = tmp_path / "inc.parquet"
    append_to_file(path, sample_table())
    other = pa.table({"different": [1, 2, 3]})
    with pytest.raises(ValueError, match="schema mismatch"):
        append_to_file(path, other)


def test_read_shards_and_inconsistent_schema(tmp_path) -> None:
    a = sharded_path(tmp_path, "intents", 0)
    b = sharded_path(tmp_path, "intents", 1)
    write_table(a, sample_table(3))
    write_table(b, sample_table(2))
    assert read_table([b, a]).num_rows == 5  # порядок детерминирован (sorted)

    c = sharded_path(tmp_path, "intents", 2)
    write_table(c, pa.table({"other": ["x"]}))
    with pytest.raises(ValueError, match="inconsistent schemas"):
        read_table([a, b, c])


def test_read_empty_list_returns_empty_table() -> None:
    assert read_table([]).num_rows == 0


def test_file_checksum_stable(tmp_path) -> None:
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    t = sample_table()
    write_table(p1, t)
    write_table(p2, t)
    assert file_checksum(p1) == file_checksum(p2)
    assert len(file_checksum(p1)) == 64


def test_sharded_path_naming(tmp_path) -> None:
    assert sharded_path(tmp_path, "emb", 7).name == "emb.00007.parquet"


# ---------------------------- embeddings -----------------------------------


def test_embeddings_roundtrip_fixed_size_list(tmp_path) -> None:
    ids = ["u1", "u2", "u3"]
    vecs = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    path = tmp_path / "emb.parquet"
    write_embeddings(path, ids, vecs, model="tfidf-svd-256")

    schema = pq.read_schema(path)
    field = schema.field("vector")
    assert pa.types.is_fixed_size_list(field.type)
    assert field.type.list_size == 3
    assert pa.types.is_float32(field.type.value_type)
    assert embedding_dim(path) == 3

    all_ids, all_vecs = [], []
    for batch_ids, batch_vecs in iter_embeddings(path, batch_size=2):
        all_ids.extend(batch_ids)
        all_vecs.extend(batch_vecs)
    assert all_ids == ids
    for got, want in zip(all_vecs, vecs, strict=True):
        assert got == pytest.approx(want, abs=1e-6)


def test_embeddings_schema_matches_written_file(tmp_path) -> None:
    path = tmp_path / "emb.parquet"
    write_embeddings(path, ["a"], [[1.0, 2.0]], model="m")
    stored = pq.read_schema(path)
    ref = embeddings_schema(dim=2)
    assert schemas_compatible(stored, ref)
    assert compatible_with_embeddings_schema(stored)
    plain = write_table(tmp_path / "x.parquet", sample_table())
    assert not compatible_with_embeddings_schema(pq.read_schema(plain))


def test_embeddings_validation_errors(tmp_path) -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        make_embeddings_table(["a", "b"], [[1.0]], model="m")
    with pytest.raises(ValueError, match="same dimension"):
        make_embeddings_table(["a", "b"], [[1.0], [1.0, 2.0]], model="m")
    with pytest.raises(ValueError, match="zero-length"):
        make_embeddings_table([], [], model="m")


def test_iter_embeddings_rejects_non_embeddings_file(tmp_path) -> None:
    path = tmp_path / "plain.parquet"
    write_table(path, sample_table())
    with pytest.raises(ValueError, match="not an embeddings file"):
        list(iter_embeddings(path))


def test_layout_integration(tmp_path) -> None:
    """Полный мини-сценарий: ensure -> запись этапа -> чтение шардов."""
    layout = ArtifactLayout(root=tmp_path, run_id="demo-42")
    layout.ensure()
    shard0 = layout.file("stage2", "intents.00000.parquet")
    shard1 = layout.file("stage2", "intents.00001.parquet")
    write_table(shard0, sample_table(3))
    write_table(shard1, sample_table(3))
    files = layout.existing_files("stage2")
    assert files == [shard0, shard1]
    combined = read_table(files)
    assert combined.num_rows == 6
    assert table_from_rows([{"x": 1}, {"x": 2}]).num_rows == 2
