"""Startup validation of store markers and recovery of the disposable index."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from sensemem.exceptions import StorageError
from sensemem.infrastructure.local.store._corroboration import EVIDENCE_RECIPE_KEY
from sensemem.infrastructure.local.zvec_index import index_recipe_for
from sensemem.kernel.contracts import Backends
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.processing import IngestionStage
from sensemem.types import IndexQuantization

_LOGGER = logging.getLogger(__name__)

STORE_METADATA_KEYS = {
    "model": "embedding.model_id",
    "space": "embedding.space_id",
    "transcription": "transcription.space_id",
    "face": "face.space_id",
    "face_analysis": "face.analysis_space_id",
    "dimension": "embedding.dimension",
    "index": "index.recipe",
}
INGESTION_RECIPE_KEY = "processing.ingestion_recipe"


@dataclass(frozen=True, slots=True)
class MetadataPlan:
    updates: Mapping[str, str]
    rebuild_index: bool


def plan_ingestion_recipe(
    stages: tuple[tuple[str, str], ...], *, previous: str | None, has_records: bool
) -> dict[str, str]:
    """Require populated stores to retain their exact ordered ingestion recipe."""
    recipe = json.dumps(
        [{"name": name, "space": space} for name, space in stages],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if previous == recipe:
        return {}
    if has_records:
        raise StorageError(
            "ingestion stage recipes changed; replay sources into a fresh data directory",
            reason="schema_unsupported",
            stage="open",
        )
    return {INGESTION_RECIPE_KEY: recipe}


def plan_metadata(
    expected: Mapping[str, str],
    stored: Mapping[str, str | None],
    *,
    has_records: bool,
    initializable: frozenset[str],
) -> MetadataPlan:
    """Validate every marker before returning changes that recovery may commit."""
    updates: dict[str, str] = {}
    rebuild_index = False
    for key, value in expected.items():
        previous = stored[key]
        if previous == value:
            continue
        if previous is None:
            updates[key] = value
        elif key == STORE_METADATA_KEYS["model"]:
            # The declared space and dimension determine vector compatibility. Model names
            # are diagnostics and may change when compatible encoders are composed or reordered.
            updates[key] = value
        elif key == STORE_METADATA_KEYS["index"] and previous in {
            index_recipe_for(mode) for mode in IndexQuantization
        }:
            # Quantization is a current instance setting over the same authoritative vectors.
            rebuild_index = True
            updates[key] = value
        else:
            raise StorageError(
                f"local store metadata mismatch for {key}: expected {value!r}, found {previous!r}"
            )
    missing = tuple(key for key in expected if stored[key] is None and key not in initializable)
    if has_records and missing:
        raise StorageError(
            f"local store metadata is missing required markers: {', '.join(missing)}"
        )
    return MetadataPlan(updates, rebuild_index)


class Recovery:
    """Reconcile one exclusively owned directory before opening its search index."""

    def __init__(
        self,
        *,
        storage: Storage,
        backends: Backends,
        settings: ResolvedSettings,
        ingestion_stages: Sequence[IngestionStage],
    ) -> None:
        self._store = storage.store
        self._backends = backends
        self._settings = settings
        self._ingestion_recipe = tuple((stage.name, stage.space) for stage in ingestion_stages)

    def reconcile_store(self, index_path: Path) -> Backends:
        """Validate stored recipes, commit metadata and queue any derived-index rebuild."""
        expected = {
            STORE_METADATA_KEYS["model"]: self._backends.embedding_model,
            STORE_METADATA_KEYS["space"]: self._backends.space_id,
            STORE_METADATA_KEYS["transcription"]: self._backends.transcription_space,
            STORE_METADATA_KEYS["dimension"]: str(self._backends.embedding_dimension),
            STORE_METADATA_KEYS["index"]: self._settings.index_recipe,
            EVIDENCE_RECIPE_KEY: (
                "independent-v2" if self._settings.independent_evidence else "complete-v2"
            ),
        }
        if self._backends.face_analyzer is not None:
            expected[STORE_METADATA_KEYS["face"]] = self._backends.face_space
            expected[STORE_METADATA_KEYS["face_analysis"]] = self._backends.face_analysis_space
        missing = not index_path.exists()
        with translate_storage_errors("validate local store metadata"):
            has_records = bool(self._store.records.list_memories(limit=1))
            ingestion_updates = plan_ingestion_recipe(
                self._ingestion_recipe,
                previous=self._store.get_metadata(INGESTION_RECIPE_KEY),
                has_records=has_records,
            )
            stored = {key: self._store.get_metadata(key) for key in expected}
            transcription_key = STORE_METADATA_KEYS["transcription"]
            if (
                self._backends.transcriber is None
                and (stored_space := stored[transcription_key]) is not None
            ):
                expected[transcription_key] = stored_space
            unused_transcription = not self._store.media.has_transcription_derivations()
            if unused_transcription and stored[transcription_key] != expected[transcription_key]:
                stored[transcription_key] = None
            face_keys = frozenset(
                {STORE_METADATA_KEYS["face"], STORE_METADATA_KEYS["face_analysis"]}
            )
            initializing_faces = (
                self._backends.face_analyzer is not None
                and all(stored[key] is None for key in face_keys)
                and not self._store.media.has_face_analyses()
            )
            plan = plan_metadata(
                expected,
                stored,
                has_records=has_records,
                initializable=(face_keys if initializing_faces else frozenset())
                | (frozenset({transcription_key}) if unused_transcription else frozenset()),
            )
        with translate_storage_errors("reconcile local store metadata"):
            if plan.rebuild_index and index_path.exists():
                shutil.rmtree(index_path)
            updates = {**plan.updates, **ingestion_updates}
            if updates:
                self._store.update_metadata(updates)
        if missing or plan.rebuild_index:
            # Checkpoint before Zvec creates a directory. An interrupted collection open must
            # leave enough durable work to finish recovery even though that directory exists.
            with translate_storage_errors("checkpoint a missing search index"):
                queued = self._store.index.queue_all_embeddings()
            if queued:
                _LOGGER.info(
                    "rebuilding the search index for %d embeddings (missing=%s, recipe changed=%s)",
                    queued,
                    missing,
                    plan.rebuild_index,
                )
        space = expected[STORE_METADATA_KEYS["transcription"]]
        return (
            self._backends
            if space == self._backends.transcription_space
            else replace(self._backends, transcription_space=space)
        )
