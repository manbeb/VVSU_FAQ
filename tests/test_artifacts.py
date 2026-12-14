"""Тесты артефактного layout (store.artifacts)."""

from __future__ import annotations

import pytest

from faq_pipeline.store.artifacts import GLOBAL_DIRS, PII_DIRS, STAGE_DIRS, ArtifactLayout


def test_stage_dirs_match_agents_md() -> None:
    assert STAGE_DIRS == (
        "raw",
        "stage1",
        "stage2",
        "stage3",
        "stage4",
        "stage5",
        "embeddings",
        "llm_cache",
    )
    assert frozenset({"raw"}) == PII_DIRS


def test_paths_under_run_dir(tmp_path) -> None:
    layout = ArtifactLayout(root=tmp_path, run_id="run-42")
    assert layout.run_dir == tmp_path / "runs" / "run-42"
    assert layout.stage("stage1") == tmp_path / "runs" / "run-42" / "stage1"
    assert layout.file("stage1", "utterances.parquet") == (
        tmp_path / "runs" / "run-42" / "stage1" / "utterances.parquet"
    )


def test_ensure_creates_all_dirs_idempotent(tmp_path) -> None:
    layout = ArtifactLayout(root=tmp_path, run_id="r1")
    layout.ensure()
    for name in STAGE_DIRS:
        assert layout.stage(name).is_dir()
    layout.ensure()  # повторный вызов не роняет пайплайн (идемпотентность)


def test_unknown_stage_rejected(tmp_path) -> None:
    layout = ArtifactLayout(root=tmp_path, run_id="r1")
    with pytest.raises(KeyError):
        layout.stage("stage99")


@pytest.mark.parametrize("bad", ["", "  ", "a/b", "..\\x", "../escape"])
def test_invalid_run_id_rejected(tmp_path, bad) -> None:
    with pytest.raises(ValueError):
        ArtifactLayout(root=tmp_path, run_id=bad)


@pytest.mark.parametrize("bad", ["", ".", "..", "sub/file.parquet", "a\\b"])
def test_invalid_filename_rejected(tmp_path, bad) -> None:
    layout = ArtifactLayout(root=tmp_path, run_id="r1")
    with pytest.raises(ValueError):
        layout.file("stage1", bad)


def test_existing_files_sorted_and_filtered(tmp_path) -> None:
    layout = ArtifactLayout(root=tmp_path, run_id="r1")
    layout.ensure()
    d = layout.stage("stage2")
    (d / "intents.00002.parquet").touch()
    (d / "intents.00001.parquet").touch()
    (d / "notes.txt").touch()
    files = layout.existing_files("stage2")
    assert [f.name for f in files] == ["intents.00001.parquet", "intents.00002.parquet"]
    # пустой несозданный этап другого run -> []
    other = ArtifactLayout(root=tmp_path, run_id="r2")
    assert other.existing_files("stage2") == []

def test_global_dirs_are_subset_of_stage_dirs() -> None:
    assert GLOBAL_DIRS <= frozenset(STAGE_DIRS)
    assert PII_DIRS <= GLOBAL_DIRS


def test_raw_and_llm_cache_are_global(tmp_path) -> None:
    a = ArtifactLayout(root=tmp_path, run_id="r1")
    b = ArtifactLayout(root=tmp_path, run_id="r2")
    assert a.stage("raw") == tmp_path / "raw"
    assert a.stage("llm_cache") == tmp_path / "llm_cache"
    assert a.stage("raw") == b.stage("raw")
    assert a.file("llm_cache", "x.json") == b.file("llm_cache", "x.json")


@pytest.mark.parametrize("name", ["stage1", "stage2", "stage3", "stage4", "stage5", "embeddings"])
def test_run_scoped_dirs_are_isolated(tmp_path, name) -> None:
    a = ArtifactLayout(root=tmp_path, run_id="r1")
    b = ArtifactLayout(root=tmp_path, run_id="r2")
    assert a.stage(name) == a.run_dir / name
    assert a.stage(name) != b.stage(name)


def test_llm_cache_written_once_visible_to_other_run(tmp_path) -> None:
    a = ArtifactLayout(root=tmp_path, run_id="r1")
    b = ArtifactLayout(root=tmp_path, run_id="r2")
    a.ensure()
    b.ensure()
    (a.stage("llm_cache") / "abc.json").write_text("{}", encoding="utf-8")
    assert (b.stage("llm_cache") / "abc.json").exists()