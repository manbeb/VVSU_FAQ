"""Layout каталога артефактов пайплайна (AGENTS.md, раздел 6).

Каноническая структура ``artifacts/``:

artifacts/
├── raw/                    # глобально: дамп источника, PII, в git не попадает
├── llm_cache/              # глобально: ключ = hash(model|schema|prompt)
└── runs/<run_id>/
    ├── stage1/ ... stage5/
    └── embeddings/

- ``raw/``        — сырая выгрузка из БД заказчика. Содержит PII, в git НЕ попадает.
- ``stage1/``     — cleaned utterances (после чистки и PII-редакции).
- ``stage2/``     — intents + embeddings + clusters.
- ``stage3/``     — pain-аналитика по кластерам.
- ``stage4/``     — RAG-кандидаты FAQ (пары Q/A с citations) и dead-letter LLM-выходов.
- ``stage5/``     — финальные FAQ-записи (контракт из AGENTS.md, раздел 7), готовые к загрузке в Postgres.
- ``embeddings/`` — векторы (fixed_size_list<float32>, см. store.parquet_io).
- ``llm_cache/``  — дисковый кэш ответов LLM (инвариант идемпотентности).

Правила:
- Каждый этап пишет только в свой каталог; каталоги этапов иммутабельны после записи
  (перезапись допустима только в рамках того же ``run_id`` — идемпотентность).
- Имена файлов артефактов: ``{name}.parquet`` либо ``{name}.{shard}.parquet``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Имена канонических подкаталогов артефактов (порядок = порядок этапов).
STAGE_DIRS: tuple[str, ...] = (
    "raw",
    "stage1",
    "stage2",
    "stage3",
    "stage4",
    "stage5",
    "embeddings",
    "llm_cache",
)

#: Подкаталоги, которые могут содержать PII и никогда не должны попадать в git.
PII_DIRS: frozenset[str] = frozenset({"raw"})

# Добавляем каталоги, общие для всех запусков
GLOBAL_DIRS: frozenset[str] = frozenset({"raw", "llm_cache"})

@dataclass(frozen=True)
class ArtifactLayout:
    """Пути к артефактам конкретного запуска пайплайна.

    Атрибуты
    -------
    root : Path
        Корень каталога артефактов (обычно ``<repo>/artifacts``).
    run_id : str
        Идентификатор запуска; используется для идемпотентной перезаписи
        и для колонки ``run_id`` в таблицах (см. sql/001_schema_postgres.sql).
    """

    root: Path
    run_id: str

    def __post_init__(self) -> None:
        if not self.run_id or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        # защита от выхода за пределы root через path traversal / абсолютные пути
        if any(sep in self.run_id for sep in ("/", "\\", "..")):
            raise ValueError("run_id must not contain path separators or '..'")

    @property
    def run_dir(self) -> Path:
        """Каталог текущего запуска: ``<root>/runs/<run_id>``."""
        return self.root / "runs" / self.run_id

    def stage(self, name: str) -> Path:
        """Путь к каталогу этапа.

        ``raw`` и ``llm_cache`` — глобальные (общие для всех запусков).
        Остальные каталоги изолированы по ``run_id``.
        """
        if name not in STAGE_DIRS:
            msg = f"unknown artifact dir {name!r}; expected one of {STAGE_DIRS}"
            raise KeyError(msg)
        base = self.root if name in GLOBAL_DIRS else self.run_dir
        return base / name

    def file(self, stage_name: str, filename: str) -> Path:
        """Путь к файлу внутри каталога этапа, например ``layout.file('stage1', 'utterances.parquet')``."""
        if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
            msg = f"filename must be a bare file name, got {filename!r}"
            raise ValueError(msg)
        return self.stage(stage_name) / filename

    def ensure(self) -> None:
        """Создаёт все каталоги этапов (идемпотентно)."""
        for name in STAGE_DIRS:
            self.stage(name).mkdir(parents=True, exist_ok=True)

    def existing_files(self, stage_name: str, suffix: str = ".parquet") -> list[Path]:
        """Отсортированный список файлов этапа с данным суффиксом (для чтения датасета)."""
        directory = self.stage(stage_name)
        if not directory.exists():
            return []
        return sorted(p for p in directory.iterdir() if p.is_file() and p.name.endswith(suffix))
