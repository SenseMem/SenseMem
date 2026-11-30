"""Shared model ownership and benchmark perception caches."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import cast

from opentelemetry import trace
from opentelemetry.trace import Tracer
from pydantic import TypeAdapter
from pydantic import ValidationError as SchemaError

from sensemem import (
    AssetRef,
    AsyncMemory,
    EmbedTask,
    MemorySpec,
    Modality,
    ModelError,
    ModelInput,
    SpeechAnalysis,
    SpeechBackend,
    ValidationError,
    VisionAnalysisBackend,
    VisionDescriptionBackend,
    VisualDescription,
    build_memory_composition,
)
from sensemem._telemetry import mark_model_requests, record_unmetered_model_usage
from sensemem.benchmarks._contracts import MODALITY_BY_SUFFIX
from sensemem.benchmarks.eval_adapters import MemoryItem
from sensemem.benchmarks.eval_arms import _media_asset_ref
from sensemem.benchmarks.eval_cache import DescriptionCache
from sensemem.benchmarks.model_config import ModelConfig
from sensemem.benchmarks.prepare_media import _has_audio
from sensemem.configuration import OpenAIGenerationConfig

_VISUAL_DESCRIPTION_CODEC = TypeAdapter(VisualDescription)


def _encode_description(value: VisualDescription) -> str:
    return _VISUAL_DESCRIPTION_CODEC.dump_json(value).decode("utf-8")


def _decode_description(value: str) -> VisualDescription:
    try:
        return _VISUAL_DESCRIPTION_CODEC.validate_json(value, strict=True)
    except (SchemaError, ValidationError) as error:
        raise ModelError(
            "cached visual description is invalid", reason="response_invalid"
        ) from error


class _CachedVisionDescriber:
    """Describe only the visuals not yet described in this benchmark invocation.

    The endpoint returns a different caption for the same image on every call, so without this
    two ingests of one corpus build different full-text documents and a paired arm cannot be
    compared with itself. Keys use the asset's own SHA-256, while the cache path is namespaced by
    run so a repeat still executes the same measured model workload.
    """

    def __init__(self, backend: VisionDescriptionBackend, cache: DescriptionCache) -> None:
        self._backend = backend
        self._cache = cache
        self._key_locks: dict[str, Lock] = {}
        self._registry_lock = Lock()

    @property
    def vision_capabilities(self) -> frozenset[Modality]:
        return self._backend.vision_capabilities

    @property
    def vision_model(self) -> str:
        return self._backend.vision_model

    @property
    def vision_space(self) -> str:
        return self._backend.vision_space

    def describe(self, inputs: Sequence[ModelInput]) -> tuple[str, ...]:
        return tuple(value.content for value in self.describe_analysis(inputs))

    def describe_analysis(self, inputs: Sequence[ModelInput]) -> tuple[VisualDescription, ...]:
        batch = tuple(inputs)
        keys = tuple(
            None if (key := _description_digest(value)) is None else "typed-v1:" + key
            for value in batch
        )
        with self._registry_lock:
            locks = [
                self._key_locks.setdefault(key, Lock())
                for key in sorted({key for key in keys if key is not None})
            ]
        with ExitStack() as acquired:
            for lock in locks:
                acquired.enter_context(lock)
            # A prior batch may have filled a shared digest while this batch waited.
            return self._describe_batch(batch, keys)

    def _describe_batch(
        self, batch: tuple[ModelInput, ...], keys: tuple[str | None, ...]
    ) -> tuple[VisualDescription, ...]:
        known = tuple(None if key is None else self._cache.get(key) for key in keys)
        pending = tuple(value for value, found in zip(batch, known, strict=True) if found is None)
        span = trace.get_current_span()
        if span.is_recording():
            span.set_attribute("sensemem.model.batch_size", len(pending))
            span.set_attribute(
                "sensemem.input.modalities",
                tuple(
                    sorted({modality.value for value in pending for modality in value.modalities})
                ),
            )
        # One call for the whole miss set, so a partially cached batch still costs one request.
        fresh: Iterator[VisualDescription]
        if not pending:
            mark_model_requests(0, token_usage_expected=0)
            fresh = iter(())
        elif isinstance(self._backend, VisionAnalysisBackend):
            fresh = iter(self._backend.describe_analysis(pending))
        else:
            fresh = iter(VisualDescription(value) for value in self._backend.describe(pending))
        described: list[VisualDescription] = []
        written: list[tuple[str, str]] = []
        for key, found in zip(keys, known, strict=True):
            if found is not None:
                described.append(_decode_description(found))
                continue
            value = next(fresh)
            if key is not None:
                written.append((key, _encode_description(value)))
            described.append(value)
        # One commit for the batch: the cache is `synchronous=FULL`, so a per-caption write cost
        # an fsync each.
        self._cache.put_many(written)
        return tuple(described)

    def close(self) -> None:
        return None


def _description_digest(value: ModelInput) -> str | None:
    """Identify one description input by the content of the assets it carries.

    An input with no resolved digest is describable but not cacheable; it is passed through
    rather than silently sharing a key with everything else in its shape.
    """
    digests = tuple(asset.sha256 for asset in value.assets if asset.sha256)
    if not digests or len(digests) != len(value.assets):
        return None
    return ":".join((*digests, value.text))


class _BorrowedSpeechBackend:
    """Skip visual-only videos before lending the shared speech backend, and analyse ahead.

    The store ingests a chunk as speech, then embedding, then write, so the GPU idles while the
    embedding request is in flight and the network idles while the speech model runs -- measured
    at about 5 s and 3.7 s of a 10 s batch. `prefetch()` analyses the next chunk's clips on one
    background thread while the store embeds and writes the current one; the store's own
    `analyze()` for those clips then finds the result here. Entries are keyed by content digest,
    which is also the store's asset id, so the source clip and the copy the store analyses are
    the same bytes. Only the analysis runs early: the store still writes chunk by chunk, so
    corpus order and every stored row are what they were.
    """

    def __init__(self, backend: object) -> None:
        self._backend = backend
        self._ahead: dict[str, Future[dict[str, SpeechAnalysis]]] = {}
        self._ahead_lock = Lock()
        # One worker: the speech model serialises on its own lock, and a second thread would
        # only queue behind it.
        self._ahead_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-ahead")

    @property
    def transcription_capabilities(self) -> frozenset[Modality]:
        return cast(SpeechBackend, self._backend).transcription_capabilities

    def prefetch(self, items: Sequence[MemoryItem]) -> None:
        """Analyse these items' audible media in the background, once per distinct clip."""
        refs = []
        for item in items:
            for atom in item.content:
                if not isinstance(atom, Path):
                    continue
                modality = MODALITY_BY_SUFFIX.get(atom.suffix.casefold())
                if modality not in self.transcription_capabilities:
                    continue
                if modality is Modality.VIDEO and not _has_audio(atom):
                    continue
                refs.append(_media_asset_ref(atom, modality))
        with self._ahead_lock:
            fresh = tuple({ref.id: ref for ref in refs if ref.id not in self._ahead}.values())
            if not fresh:
                return
            future = self._ahead_worker.submit(self._analyze_by_id, fresh)
            for ref in fresh:
                self._ahead[ref.id] = future

    def _analyze_by_id(self, assets: Sequence[AssetRef]) -> dict[str, SpeechAnalysis]:
        analyses = cast(SpeechBackend, self._backend).analyze(assets)
        if len(analyses) != len(assets):
            raise RuntimeError("speech backend returned the wrong number of analyses")
        return {asset.id: analysis for asset, analysis in zip(assets, analyses, strict=True)}

    @property
    def transcription_model(self) -> str:
        return cast(SpeechBackend, self._backend).transcription_model

    @property
    def transcription_space(self) -> str:
        return cast(SpeechBackend, self._backend).transcription_space

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[SpeechAnalysis, ...]:
        selected = tuple(
            asset.modality is not Modality.VIDEO or asset.path is None or _has_audio(asset.path)
            for asset in assets
        )
        audible = tuple(asset for asset, include in zip(assets, selected, strict=True) if include)
        with self._ahead_lock:
            futures = {
                asset.id: self._ahead.pop(asset.id) for asset in audible if asset.id in self._ahead
            }
        ahead: dict[str, SpeechAnalysis] = {}
        for asset_id, future in futures.items():
            # A prefetch that failed is simply analysed again here, where the error belongs to
            # the write that needed it.
            with suppress(Exception):
                ahead[asset_id] = future.result()[asset_id]
        missing = tuple(asset for asset in audible if asset.id not in ahead)
        if missing:
            generated = cast(SpeechBackend, self._backend).analyze(missing)
        else:
            record_unmetered_model_usage(request_count=0)
            generated = ()
        if len(generated) != len(missing):
            raise RuntimeError("speech backend returned the wrong number of analyses")
        fresh = dict(zip((asset.id for asset in missing), generated, strict=True))
        return tuple(
            (ahead.get(asset.id) or fresh[asset.id])
            if include
            else SpeechAnalysis(turns=(), speakers=())
            for asset, include in zip(assets, selected, strict=True)
        )

    def shutdown_prefetch(self) -> None:
        """Finish running look-ahead, cancel queued work, and reject later submissions."""
        self._ahead_worker.shutdown(wait=True, cancel_futures=True)
        with self._ahead_lock:
            self._ahead.clear()

    def resources(self) -> tuple[()]:
        return ()

    def close(self) -> None:
        return None


class _BackendPool:
    """Load model weights once and lend them to every isolated store."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        memory_config: MemorySpec | None = None,
        tracer: Tracer | None = None,
        description_cache: Path | None = None,
    ) -> None:
        self._description_cache: DescriptionCache | None = None
        self._tracer = trace.get_tracer("sensemem.benchmarks.eval") if tracer is None else tracer
        self.embedding_warmup_count = 0
        if memory_config is None:
            raise ValueError(
                "benchmark execution requires --config with an explicit embedding section"
            )
        if isinstance(memory_config.generation, OpenAIGenerationConfig):
            update: dict[str, object] = {"modalities": config.generation_capabilities}
            if config.generation_min_video_seconds is not None:
                update["min_video_seconds"] = config.generation_min_video_seconds
            memory_config = memory_config.model_copy(
                update={"generation": memory_config.generation.model_copy(update=update)}
            )
        composition = build_memory_composition(memory_config)
        self._composition = composition
        plugins = composition.plugins
        transcriber = (
            cast(SpeechBackend, _BorrowedSpeechBackend(plugins.transcriber))
            if isinstance(plugins.transcriber, SpeechBackend)
            else plugins.transcriber
        )
        vision_describer = plugins.vision_describer
        if vision_describer is not None and description_cache is not None:
            self._description_cache = DescriptionCache(
                description_cache, vision_describer.vision_space
            )
            vision_describer = cast(
                VisionDescriptionBackend,
                _CachedVisionDescriber(vision_describer, self._description_cache),
            )
        self._plugins = replace(
            plugins,
            transcriber=transcriber,
            vision_describer=vision_describer,
        )
        # Answer-time reinforcement is a product behaviour, not a measured one: it makes a
        # question's retrieval depend on which earlier questions ran, and under concurrency on
        # the order their updates committed, so a run stops being reproducible from its seed.
        self._settings = replace(composition.settings, reinforce_on_answer=False)
        self._plugins.embedder.embed(
            (ModelInput(text="SenseMem benchmark warmup"),),
            task=EmbedTask.QUERY,
        )
        self.embedding_warmup_count = 1

    def prefetch_speech(self, items: Sequence[MemoryItem]) -> None:
        """Analyse the next chunk's speech while a store embeds and writes the current one."""
        if isinstance(self._plugins.transcriber, _BorrowedSpeechBackend):
            self._plugins.transcriber.prefetch(items)

    def memory(self, data_dir: Path) -> AsyncMemory:
        # Keep the validated policy object intact across the public SDK boundary without
        # transferring ownership of pooled backends to per-unit stores.
        return AsyncMemory.from_plugins(
            data_dir,
            plugins=self._plugins,
            tracer=self._tracer,
            settings=self._settings,
            close_plugins=False,
        )

    def close(self) -> None:
        if isinstance(self._plugins.transcriber, _BorrowedSpeechBackend):
            self._plugins.transcriber.shutdown_prefetch()
        if self._description_cache is not None:
            with suppress(Exception):
                self._description_cache.close()
            self._description_cache = None
        self._composition.close()
