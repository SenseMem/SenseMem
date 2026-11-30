"""Identity governance: naming, consent, linking, unlinking, and erasure."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone

from opentelemetry.trace import Tracer

from sensemem._telemetry import (
    IDENTITY_NAMES_BOUND,
    IDENTITY_NAMES_REFUSED,
)
from sensemem.control import IDENTITY_LINK_RECIPE, dump_operation, operation_key
from sensemem.control_values import (
    MemoryIntent,
    MemoryOperation,
    MemoryOperationRecord,
    MemoryTrigger,
)
from sensemem.exceptions import (
    IdentityNotFoundError,
    MemoryNotFoundError,
    ModelError,
    ValidationError,
)
from sensemem.identity import (
    ConsentClaim,
    ConsentState,
    IdentityChange,
    IdentityClaim,
    IdentityErasure,
    IdentityProfile,
    PerceptionCoverage,
    PerceptionKind,
    PerceptionResult,
    PerceptionSkipReason,
)
from sensemem.infrastructure.local.store.rows import (
    StoredAsset,
    StoredEmbedding,
    StoredMemory,
    StoredOperation,
)
from sensemem.kernel.content import prepare_memory
from sensemem.kernel.contracts import Backends
from sensemem.kernel.derived import (
    OperationAssets,
    has_indexed_speech,
    speaker_labels,
)
from sensemem.kernel.embedding import Embedding
from sensemem.kernel.execution import Execution
from sensemem.kernel.formation import Formation, RejectedOperation
from sensemem.kernel.formation_rules import (
    CONSENT_RECIPE,
    NAMING_RECIPE,
    consent_proposal,
    formation_context,
    formation_memory_id,
    formation_memory_type,
    naming_proposal,
)
from sensemem.kernel.hydration import operation_record
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.projection import Projection
from sensemem.kernel.runtime import Storage, retry_stale_operation, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.speech import Speech
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import (
    validated_identifier,
    validated_identity_name,
)
from sensemem.kernel.vision import Vision
from sensemem.models.base import SpeechBackend
from sensemem.perception import VisualDescription
from sensemem.types import EvidenceBasis, Modality, RecordKind

LOGGER = logging.getLogger(__name__)


def _perception_coverage(
    assets: Sequence[StoredAsset],
    *,
    kind: PerceptionKind,
    kinds: frozenset[PerceptionKind] | None,
    modalities: set[Modality],
    available: bool,
    supported: frozenset[Modality],
) -> tuple[PerceptionCoverage, ...]:
    """Describe the execution scope independently of whether recognition found a person."""
    coverage = []
    for asset in assets:
        reason: PerceptionSkipReason | None = None
        if kinds is not None and kind not in kinds:
            reason = "not_requested"
        elif Modality(asset.modality) not in modalities:
            reason = "unsupported_modality"
        elif not available:
            reason = "backend_not_configured"
        elif Modality(asset.modality) not in supported:
            reason = "unsupported_modality"
        coverage.append(PerceptionCoverage(kind=kind, asset_id=asset.asset_id, reason=reason))
    return tuple(coverage)


class Identities(Traced):
    """Naming, consent, linking, unlinking, and erasing the people memories are about."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        backends: Backends,
        lifecycle: Lifecycle,
        materializer: Materializer,
        speech: Speech,
        embedding: Embedding,
        projection: Projection,
        vision: Vision,
        formation: Formation,
        settings: ResolvedSettings,
        execution: Execution,
    ) -> None:
        super().__init__(tracer)
        self._formation_lock = storage.formation_lock
        self._store = storage.store
        self._write_lock = storage.write_lock
        self._backends = backends
        self._lifecycle = lifecycle
        self._materializer = materializer
        self._speech = speech
        self._embedding = embedding
        self._projection = projection
        self._vision = vision
        self._formation = formation
        self._settings = settings
        self._execution = execution

    def perceive_memory(
        self, memory_id: str, *, kinds: frozenset[PerceptionKind] | None = None
    ) -> PerceptionResult:
        if kinds is not None and (
            not isinstance(kinds, frozenset) or not kinds or not kinds <= {"speech", "faces"}
        ):
            raise ValidationError("kinds must be a non-empty frozenset of speech and/or faces")
        selected: frozenset[PerceptionKind] = kinds if kinds is not None else frozenset()
        if kinds is None:
            if isinstance(self._backends.transcriber, SpeechBackend):
                selected |= {"speech"}
            if self._backends.face_analyzer is not None:
                selected |= {"faces"}
        with (
            self._trace("sensemem.perceive", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
        ):
            operation = OperationAssets(lease)
            normalized_id = validated_identifier(memory_id, "memory_id")
            with self._write_lock, translate_storage_errors("read perception memory"):
                memory = self._store.records.read_memory(normalized_id)
                if memory is None:
                    raise MemoryNotFoundError(f"memory does not exist: {normalized_id}")
                assets = tuple({asset.asset_id: asset for asset in memory.assets}.values())
                self._lifecycle.lease_assets(assets, operation.leased)
            coverage: list[PerceptionCoverage] = []
            perception_specs: tuple[
                tuple[PerceptionKind, set[Modality], bool, frozenset[Modality], str], ...
            ] = (
                (
                    "speech",
                    {Modality.AUDIO, Modality.VIDEO},
                    isinstance(self._backends.transcriber, SpeechBackend),
                    self._backends.transcription_capabilities,
                    "configured transcription backend does not provide speaker recognition",
                ),
                (
                    "faces",
                    {Modality.IMAGE, Modality.VIDEO},
                    self._backends.face_analyzer is not None,
                    self._backends.face_capabilities,
                    "no face backend is configured",
                ),
            )
            for kind, modalities, available, supported, missing in perception_specs:
                coverage.extend(
                    _perception_coverage(
                        assets,
                        kind=kind,
                        kinds=kinds,
                        modalities=modalities,
                        available=available,
                        supported=supported,
                    )
                )
                if kind not in selected:
                    continue
                relevant = {Modality(asset.modality) for asset in assets} & modalities
                if relevant and not available:
                    raise ModelError(missing, reason="backend_not_configured")
                unsupported = relevant - supported
                if unsupported and kinds is not None:
                    names = ", ".join(sorted(value.value for value in unsupported))
                    raise ModelError(
                        f"configured {kind} backend does not support: {names}",
                        reason="unsupported_modality",
                    )
            operation.persisted.update(asset.asset_id for asset in assets)
            self.perceive(assets, operation, kinds=selected)
            return PerceptionResult(
                coverage=tuple(coverage),
                speech=tuple(
                    segment
                    for asset in assets
                    for segment in operation.speech_segments.get(asset.asset_id, ())
                ),
                faces=tuple(
                    face
                    for asset in assets
                    for face in operation.face_observations.get(asset.asset_id, ())
                ),
            )

    def identity(self, identity_id: str) -> IdentityProfile | None:
        with (
            self._trace("sensemem.identity", kind="operation"),
            self._lifecycle.operation(),
            self._write_lock,
        ):
            requested_id = validated_identifier(identity_id, "identity_id")
            with translate_storage_errors("read identity profile"):
                return self._store.identities.identity_profile(requested_id)

    def record_consent(
        self,
        identity_id: str,
        state: ConsentState,
        *,
        note: str | None = None,
    ) -> MemoryOperationRecord | None:
        requested_id = validated_identifier(identity_id, "identity_id")
        if not isinstance(state, ConsentState):
            raise ValidationError("state must be a ConsentState")
        claim = ConsentClaim(identity_id=requested_id, state=state, note=note)
        with (
            self._trace("sensemem.record_consent", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
            # Serialize identity policy changes; formation takes the write lock only after
            # preparing model output, in the same lock order as consolidation.
            self._formation_lock,
        ):
            operation = OperationAssets(lease)
            with translate_storage_errors("read identity memories"):
                normalized_id = self._store.identities.resolve_identity_id(requested_id)
                known = normalized_id is not None and (
                    self._store.identities.identity_memory_ids(normalized_id) is not None
                )
            if normalized_id is None or not known:
                raise IdentityNotFoundError(f"identity does not exist: {requested_id}")
            return self._assert_consent(
                replace(claim, identity_id=normalized_id),
                operation=operation,
            )

    def consent(self, identity_id: str) -> ConsentState | None:
        with (
            self._trace("sensemem.consent", kind="operation"),
            self._lifecycle.operation(),
            self._write_lock,
        ):
            requested_id = validated_identifier(identity_id, "identity_id")
            with translate_storage_errors("read identity consent"):
                return self._store.identities.identity_consent(requested_id)

    def _assert_consent(
        self,
        claim: ConsentClaim,
        *,
        operation: OperationAssets,
    ) -> MemoryOperationRecord | None:
        """Commit one consent statement as a bound STATE assertion with its own log row.

        Structurally the twin of _assert_identity_name: the assertion is the record, the
        projection reads it, and the log row is what makes it auditable and reversible. A STATE
        rather than an ENTITY kind because that is what it is -- how this person may be
        processed, right now -- and because it keeps consent out of the naming lineage the
        registry projects.
        """
        proposal = consent_proposal(claim)
        now = datetime.now(timezone.utc)
        context = replace(
            formation_context(
                None,
                proposal,
                model_id=None,
                recipe=CONSENT_RECIPE,
                recorded_at=now,
                identity_id=claim.identity_id,
            ),
            # No validity interval, unlike an ordinary STATE. A state of the world holds over a
            # period and a later one splits it; a consent statement simply stands until the
            # subject makes another, so the lineage rule retires the old one outright instead of
            # carrying a past-covering version that would go on projecting beside the new one.
            valid_from=None,
        )
        prepared = replace(
            prepare_memory(
                self._materializer.materialize_content(proposal.content, operation.lease),
                occurred_at=None,
                occurred_end=None,
                metadata=None,
                memory_type=formation_memory_type(proposal.kind),
            ),
            memory_id=formation_memory_id(
                claim.identity_id,
                proposal,
                recipe=CONSENT_RECIPE,
                context=context,
            ),
            context=context,
        )
        proposed = MemoryOperation(
            intent=MemoryIntent.CONSENT,
            consent=claim,
            rationale="the data subject stated how they may be processed",
        )
        key = operation_key(proposed, recipe=CONSENT_RECIPE)
        with translate_storage_errors("check a consent operation"):
            if self._store.control.read_operations(operation_key=key):
                return None
        logged = self._formation.commit(
            ((prepared, None, proposal.confidence),),
            (),
            assets=operation,
            completed_at=now,
            recipe=CONSENT_RECIPE,
            operation=StoredOperation(
                operation_key=key,
                intent=proposed.intent.value,
                trigger=MemoryTrigger.MANUAL.value,
                recipe=CONSENT_RECIPE,
                operation_json=dump_operation(proposed),
                applied_at=now,
            ),
        )
        return None if logged is None else operation_record(logged)

    def unlink_identity(self, alias_id: str) -> str | None:
        with (
            self._trace("sensemem.unlink_identity", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
            # _formation_lock before _write_lock, the same order consolidate()'s apply
            # phase and add()'s formation use: a split must not land while a consolidate apply
            # pass is in progress, and taking the two locks in a different order here would
            # deadlock against that path. Re-embedding runs outside `_write_lock`.
            self._formation_lock,
        ):
            operation = OperationAssets(lease)
            requested_id = validated_identifier(alias_id, "alias_id")
            memories, embeddings = self._unlinked_speaker_index(requested_id, operation)
            with self._write_lock:
                with translate_storage_errors("unlink identity"):
                    restored = self._store.identities.unlink_identity(
                        requested_id,
                        memories=memories,
                        embeddings=embeddings,
                        operation=self._identity_split_operation(requested_id),
                    )
                self._projection.drain()
            return restored

    def _identity_split_operation(self, alias_id: str) -> StoredOperation | None:
        """Build the CORRECT log row one split commits with, or None when there is no merge.

        An ID that is not a merge alias resolves to itself, and the store refuses the split
        anyway, so there is nothing to log and no row is built.
        """
        with translate_storage_errors("read identity alias"):
            survivor = self._store.identities.resolve_identity_id(alias_id)
        if survivor is None or survivor == alias_id:
            return None
        proposed = MemoryOperation(
            intent=MemoryIntent.CORRECT,
            identity=IdentityChange(identity_id=survivor, moved_ids=(alias_id,)),
            rationale="the host split this face-and-voice merge",
        )
        return StoredOperation(
            operation_key=operation_key(proposed, recipe=IDENTITY_LINK_RECIPE),
            intent=proposed.intent.value,
            trigger=MemoryTrigger.MANUAL.value,
            recipe=IDENTITY_LINK_RECIPE,
            operation_json=dump_operation(proposed),
            applied_at=datetime.now(timezone.utc),
        )

    def _unlinked_speaker_index(
        self,
        alias_id: str,
        operation: OperationAssets,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        """Rebuild the indexed speech text that a pending unlink is about to invalidate.

        Reversing a merge moves every segment of the contributed modality back, so text
        indexed under the surviving identity's name would go on quoting a name that is no
        longer the speaker's, and answer to it in search. Only a voice contribution matters
        here: a face name is projected at answer time and never written into stored content.
        """
        with translate_storage_errors("read identity memories"):
            if self._store.identities.identity_alias_modality(alias_id) != "voice":
                return (), ()
            target_id = self._store.identities.resolve_identity_id(alias_id)
        if target_id is None:
            return (), ()
        # Every one of the target's segments moves to the restored identity, and a merge keeps
        # one profile which the target keeps, so no naming assertion is bound to the identity
        # coming back: its projection is a nameless speaker. Asking the store would resolve the
        # alias straight back to the target and answer with the wrong person's name.
        return self.reindex_speech(
            alias_id,
            speaker_name=None,
            operation=operation,
            previous_speaker_id=target_id,
        )

    def deleted_naming_index(
        self,
        memory_id: str,
        operation: OperationAssets,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        """Rebuild indexed speech text for the projection a pending delete will leave behind.

        Deleting the record that names somebody is the ordinary delete path applied to an
        extraordinary record. The name it projected has to stop answering to search in the same
        commit that removes the assertion, so the text is rebuilt from the assertion that will
        still be visible afterwards -- usually none, which reindexes the speaker as nameless.
        Deleting a memory an assertion cites as its only evidence takes the assertion with it,
        so the store answers for those too rather than only for the assertion itself.
        """
        with self._write_lock, translate_storage_errors("read identity naming assertion"):
            removed, projection = self._store.identities.naming_projection_after_delete(memory_id)
        if self._settings.independent_evidence:
            with self._write_lock, translate_storage_errors("read affected speech memories"):
                memory_ids = sorted(
                    {
                        memory_id
                        for identity_id, _projected in projection
                        for memory_id in self._store.identities.speaker_memory_ids(identity_id)
                        or ()
                    }
                    - set(removed)
                )
                affected = self._store.records.read_memories(memory_ids)
                indexed = tuple(memory for memory in affected if has_indexed_speech(memory))
                self._lifecycle.lease_assets(
                    tuple(asset for memory in indexed for asset in memory.assets), operation.leased
                )
            if not indexed:
                return (), ()
            # All previewed names travel together: two people may share one
            # document, which must be embedded once with both resulting names.
            return self.refresh_naming_memories(dict(projection), indexed, operation=operation)
        memories: tuple[StoredMemory, ...] = ()
        embeddings: tuple[StoredEmbedding, ...] = ()
        for identity_id, projected in projection:
            reindexed, revectored = self.reindex_speech(
                identity_id,
                speaker_name=projected,
                operation=operation,
            )
            # The deleted record can be one of the speaker's own memories. Handing it back as a
            # replacement would ask the same transaction to reindex a row it is removing.
            memories += tuple(memory for memory in reindexed if memory.memory_id not in removed)
            embeddings += tuple(
                embedding for embedding in revectored if embedding.memory_id not in removed
            )
        return memories, embeddings

    def refresh_speaker_memories(
        self,
        memories: Sequence[StoredMemory],
        *,
        speaker_id: str,
        speaker_name: str | None,
        operation: OperationAssets,
        previous_speaker_id: str | None = None,
        update_operation: bool = True,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        refreshed = self._speech.refresh_speech_contents(
            memories,
            speakers={
                speaker_id: (speaker_id, speaker_name),
                **(
                    {previous_speaker_id: (speaker_id, speaker_name)}
                    if previous_speaker_id is not None
                    else {}
                ),
            },
            operation=operation,
            update_operation=update_operation,
        )
        return self._embedding.embed_refreshed_memories(refreshed, operation)

    def refresh_naming_memories(
        self,
        names: Mapping[str, str | None],
        memories: Sequence[StoredMemory],
        *,
        operation: OperationAssets,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        """Repaint all changed names together, including shared speech documents."""
        refreshed = self._speech.refresh_speech_contents(
            tuple(memory for memory in memories if has_indexed_speech(memory)),
            speakers={identity_id: (identity_id, name) for identity_id, name in names.items()},
            operation=operation,
            update_operation=True,
        )
        return self._embedding.embed_refreshed_memories(refreshed, operation)

    def projected_identity(self, identity_id: str) -> tuple[str | None, str | None]:
        with translate_storage_errors("read identity naming assertion"):
            return self._store.identities.projected_identity_name(identity_id)

    def reindex_speech(
        self,
        identity_id: str,
        *,
        speaker_name: str | None,
        operation: OperationAssets,
        previous_speaker_id: str | None = None,
        expected: list[StoredMemory] | None = None,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        """Rebuild every indexed memory whose speech projection names one identity.

        This always runs beside a projection recompute, so the text a search matches and the
        name identities reports are written from the same assertion in one commit.
        """
        with self._write_lock, translate_storage_errors("read identity memories"):
            memory_ids = self._store.identities.speaker_memory_ids(
                previous_speaker_id or identity_id
            )
            if not memory_ids:
                return (), ()
            stored = self._store.records.read_memories(memory_ids)
            indexed = tuple(memory for memory in stored if has_indexed_speech(memory))
            self._lifecycle.lease_assets(
                tuple(asset for memory in indexed for asset in memory.assets), operation.leased
            )
        if expected is not None:
            expected.extend(indexed)
        if not indexed:
            return (), ()
        return self.refresh_speaker_memories(
            indexed,
            speaker_id=identity_id,
            speaker_name=speaker_name,
            previous_speaker_id=previous_speaker_id,
            update_operation=previous_speaker_id is None,
            operation=operation,
        )

    def register_identity(
        self,
        identity_id: str,
        name: str,
        *,
        relationship: str | None = None,
    ) -> None:
        requested_id = validated_identifier(identity_id, "identity_id")
        normalized_name = validated_identity_name(name)
        normalized_relationship = (
            None
            if relationship is None
            else validated_identity_name(relationship, "identity relationship")
        )
        with (
            self._trace("sensemem.register_identity", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
            # Naming shares the policy lock with consolidation. Its model preparation runs
            # before formation acquires the write lock for the atomic commit.
            self._formation_lock,
        ):
            operation = OperationAssets(lease)
            with translate_storage_errors("read identity memories"):
                normalized_id = self._store.identities.resolve_identity_id(requested_id)
                if normalized_id is None:
                    identity_exists = False
                    memory_ids = None
                else:
                    identity_exists = (
                        self._store.identities.identity_memory_ids(normalized_id) is not None
                    )
                    speaker_memory_ids = self._store.identities.speaker_memory_ids(normalized_id)
                    memory_ids = () if speaker_memory_ids is None else speaker_memory_ids
            if not identity_exists:
                raise IdentityNotFoundError(f"identity does not exist: {requested_id}")
            assert normalized_id is not None
            assert memory_ids is not None
            # _assert_identity_name prepares the affected speech documents before it commits,
            # then writes the assertion, registry projection, documents, vectors, and log in one
            # SQLite transaction.
            self._assert_identity_name(
                normalized_id,
                normalized_name,
                relationship=(
                    normalized_relationship
                    if normalized_relationship is not None
                    else self._recorded_relationship(normalized_id)
                ),
                operation=operation,
            )

    def _recorded_relationship(self, identity_id: str) -> str | None:
        _name, relationship = self.projected_identity(identity_id)
        return relationship

    def _assert_identity_name(
        self,
        identity_id: str,
        name: str,
        *,
        relationship: str | None,
        operation: OperationAssets,
        sources: Sequence[str] = (),
    ) -> str:
        """Record naming one person as a typed ENTITY claim bound to that identity.

        A host statement carries USER_STATEMENT and no model or source. A model-inferred
        speaker name carries its visual model, recipe, and observed source memories; the
        ordinary evidence projection governs its visibility and removal. Both are versioned
        ENTITY assertions, logged as IDENTIFY and reversible through rollback().

        Re-asserting the same name and relationship is idempotent, because the derived memory ID
        is a function of the claim; a different name supersedes through the shared lineage.
        """
        inferred = bool(sources)
        recipe = (
            f"sensemem-speaker-naming-v2:{self._backends.vision_space}"
            if inferred
            else NAMING_RECIPE
        )
        model_id = self._backends.vision_model if inferred else None
        proposal = naming_proposal(
            name,
            relationship,
            basis=EvidenceBasis.MODEL_INFERENCE if inferred else EvidenceBasis.USER_STATEMENT,
        )
        now = datetime.now(timezone.utc)
        context = replace(
            formation_context(
                None,
                proposal,
                model_id=model_id,
                recipe=recipe,
                recorded_at=now,
                identity_id=identity_id,
            ),
            evidence_ids=tuple(sorted(sources)),
        )
        prepared = replace(
            prepare_memory(
                self._materializer.materialize_content(proposal.content, operation.lease),
                occurred_at=None,
                occurred_end=None,
                metadata=None,
                memory_type=formation_memory_type(proposal.kind),
            ),
            memory_id=formation_memory_id(
                identity_id,
                proposal,
                recipe=recipe,
                context=context,
            ),
            context=context,
        )
        proposed = MemoryOperation(
            intent=MemoryIntent.IDENTIFY,
            claim=IdentityClaim(identity_id=identity_id, name=name, relationship=relationship),
            evidence_ids=context.evidence_ids,
            rationale="a visual model inferred this speaker's name from the cited recordings"
            if inferred
            else "the host registered this name",
        )
        base_key = operation_key(proposed, recipe=recipe)
        with translate_storage_errors("check a naming operation"):
            key = self._store.control.naming_operation_key(base_key, prepared.memory_id)
        # _register_identity holds _formation_lock for this whole call (the same lock
        # add()'s automatic formation holds across its own _commit_formation, see
        # _form_sources), so this IDENTIFY commit cannot land while a consolidate apply pass
        # is in progress either.
        retry_stale_operation(
            lambda: self._formation.commit(
                tuple((prepared, source, proposal.confidence) for source in sources)
                if inferred
                else ((prepared, None, proposal.confidence),),
                (),
                assets=operation,
                completed_at=now,
                recipe=recipe,
                # Re-asserting a standing name changes nothing, so it logs nothing: the operation
                # key is already active and the log's unique index would refuse it anyway.
                operation=(
                    None
                    if key is None
                    else StoredOperation(
                        operation_key=key,
                        intent=proposed.intent.value,
                        trigger=MemoryTrigger.EVIDENCE.value
                        if inferred
                        else MemoryTrigger.MANUAL.value,
                        model_id=model_id,
                        recipe=recipe,
                        operation_json=dump_operation(proposed),
                        applied_at=now,
                    )
                ),
                require_visible=context.evidence_ids,
                projection_identity_id=identity_id,
            ),
            busy_message="identity projection is busy; retry the update",
        )
        return prepared.memory_id

    def forget_identity(self, identity_id: str) -> IdentityErasure:
        requested_id = validated_identifier(identity_id, "identity_id")
        with (
            self._trace("sensemem.forget_identity", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
            # _formation_lock before _write_lock, the same order consolidate()'s apply
            # phase and add()'s formation use: an irreversible erasure must not land while a
            # consolidate apply pass is in progress, and taking the two locks in a different
            # order here would deadlock against that path. Re-embedding runs outside `_write_lock`.
            self._formation_lock,
        ):
            operation = OperationAssets(lease)
            with self._write_lock, translate_storage_errors("read identity memories"):
                normalized_id = self._store.identities.resolve_identity_id(requested_id)
                known = normalized_id is not None and (
                    self._store.identities.identity_memory_ids(normalized_id) is not None
                )
            if normalized_id is None or not known:
                raise IdentityNotFoundError(f"identity does not exist: {requested_id}")
            # speaker_name=None is the projection of a person with no naming assertion left,
            # which is what erasure makes them. The rebuilt documents are handed to the store so
            # the erasure and the reindex commit in one transaction: a crash between them would
            # leave the name searchable for a person whose template was already gone.
            memories, embeddings = self.reindex_speech(
                normalized_id,
                speaker_name=None,
                operation=operation,
            )
            with self._write_lock:
                with translate_storage_errors("forget identity"):
                    erased = self._store.identities.forget_identity(
                        normalized_id,
                        memories=memories,
                        embeddings=embeddings,
                        operation=self._identity_erasure_operation(normalized_id),
                    )
                if erased is None:
                    raise IdentityNotFoundError(f"identity does not exist: {requested_id}")
                erasure, orphaned = erased
                self._lifecycle.queue_asset_cleanup(orphaned)
                self._projection.drain()
            return erasure

    def _identity_erasure_operation(self, identity_id: str) -> StoredOperation:
        """Build the irreversible log row one identity erasure commits with.

        Erasure is physical forgetting of a person, so the row is audit history and nothing
        else: it carries the identity, its aliases, and the naming assertions the erasure
        deleted -- ids and counts, never content -- and rollback() refuses it. That is the
        marker that separates this from the cognitive FORGET a row with target_ids records.
        """
        with translate_storage_errors("read identity aliases"):
            members = self._store.identities.identity_equivalence_class(identity_id)
        proposed = MemoryOperation(
            intent=MemoryIntent.FORGET,
            identity=IdentityChange(
                identity_id=identity_id,
                moved_ids=() if members is None else members[1:],
            ),
            rationale="the data subject asked to be erased",
        )
        return StoredOperation(
            operation_key=operation_key(proposed, recipe=IDENTITY_LINK_RECIPE),
            intent=proposed.intent.value,
            trigger=MemoryTrigger.MANUAL.value,
            recipe=IDENTITY_LINK_RECIPE,
            operation_json=dump_operation(proposed),
            applied_at=datetime.now(timezone.utc),
        )

    def bind_speaker_names(self, operation: OperationAssets) -> None:
        """Register the staged names, now that the memory carrying the voices is readable.

        The assertion cites the original recordings, its producing model and recipe. It uses
        MODEL_INFERENCE and ordinary independent-support visibility, rather than the host
        authority of register_identity().

        A different standing name is never overwritten. The name came from a model reading a
        transcript, and one mishearing would rewrite every document that person appears in; the
        host's own register_identity stays the only thing that can replace a name. A name
        supplies no authority to bind a voice to a face.
        """
        bindings = dict(operation.speaker_names)
        operation.speaker_names.clear()
        bound = 0
        refused = 0
        for identity_id, (name, asset_ids) in bindings.items():
            with self._formation_lock:
                with translate_storage_errors("read identity profile"):
                    profile = self._store.identities.identity_profile(identity_id)
                try:
                    proposed = None if profile is None else validated_identity_name(name)
                except ValidationError:
                    proposed = None
                if profile is None or proposed is None:
                    # A merged/deleted identity or invalid name named nobody.
                    operation.speaker_names_refused += 1
                    continue
                if profile.name == proposed and profile.confirmed:
                    continue
                if profile.name is not None and profile.name != proposed:
                    refused += 1
                    LOGGER.warning(
                        "a distilled name conflicts with an existing name; "
                        "keeping the registered name"
                    )
                    continue
                with translate_storage_errors("read naming evidence"):
                    source_ids = self._store.media.asset_memory_ids(tuple(asset_ids))
                    stored = self._store.records.read_memories(source_ids)
                sources = tuple(
                    source.memory_id
                    for source in stored
                    if source.context is None or source.context.kind is RecordKind.OBSERVATION
                )
                if not sources:
                    refused += 1
                    continue
                self._assert_identity_name(
                    profile.identity_id,
                    proposed,
                    relationship=profile.relationship,
                    operation=operation,
                    sources=sources,
                )
            bound += 1
        refused += operation.speaker_names_refused
        operation.speaker_names_refused = 0
        if bound or refused:
            with self._trace("sensemem.identity.names", kind="stage") as span:
                span.set_attribute(IDENTITY_NAMES_BOUND, bound)
                span.set_attribute(IDENTITY_NAMES_REFUSED, refused)

    def stage_speaker_names(
        self,
        descriptions: Mapping[str, VisualDescription],
        operation: OperationAssets,
    ) -> None:
        """Collect the names a caption's facts stated for this write's own diarised speakers.

        A stated name is the one distillation that is more than indexed text: it re-keys the
        person in every document that mentions them, now and for every later clip that resolves
        to the same voice, which is what carries an identity across clips at all.

        Only a label this asset's own recognizer produced can be resolved, so a fact naming a
        speaker who is not in this clip is dropped rather than guessed at -- counted into
        operation.speaker_names_refused, the same drop tally _bind_speaker_names adds to and
        reports, so a fact naming a label nobody produced is not simply invisible. Cached
        descriptions are read too: re-ingesting a corpus must reach the same named store as the
        first ingest, and re-asserting a standing name is a no-op.
        """
        for asset_id, description in descriptions.items():
            segments = operation.speech_segments.get(asset_id)
            if not segments:
                continue
            identities = {label: identity for identity, label in speaker_labels(segments).items()}
            for proposed in description.speaker_names:
                identity_id = identities.get(proposed.speaker_label)
                if identity_id is None:
                    operation.speaker_names_refused += 1
                    continue
                standing = operation.speaker_names.setdefault(identity_id, (proposed.name, set()))
                if standing[0] != proposed.name:
                    operation.speaker_names_refused += 1
                    continue
                standing[1].add(asset_id)

    def known_speaker_names(self, asset_id: str, operation: OperationAssets) -> dict[str, str]:
        """Map this asset's speaker_N labels to whatever name is already known for them.

        "Known now" is a name this very batch's own facts just staged (operation.speaker_names)
        or a name an already-registered identity carries on its recognized segments; a name a
        later write asserts is not, which is the write-time/retrieval-time split documented on
        project_fact_labels.
        """
        segments = operation.speech_segments.get(asset_id)
        if not segments:
            return {}
        names: dict[str, str] = {}
        for identity_id, label in speaker_labels(segments).items():
            staged = operation.speaker_names.get(identity_id)
            name = None if staged is None else staged[0]
            if name is None:
                name = next(
                    (
                        segment.speaker_name
                        for segment in segments
                        if segment.speaker_id == identity_id and segment.speaker_name
                    ),
                    None,
                )
            if name:
                names[label] = name
        return names

    def perceive(
        self,
        assets: Sequence[StoredAsset],
        operation: OperationAssets,
        *,
        kinds: frozenset[PerceptionKind] = frozenset({"speech", "faces"}),
    ) -> None:
        """Recognize voice and face independently; co-occurrence never binds two people."""
        speech = self._speech.answer_speech_assets(assets) if "speech" in kinds else ()
        faces = self._vision.answer_face_assets(assets) if "faces" in kinds else ()
        if speech and faces:
            with self._execution.overlap_speech(
                self._speech.recognize, speech, operation
            ) as pending:
                self._vision.recognize(faces, operation)
                pending.result()
        elif speech:
            self._speech.recognize(speech, operation)
        elif faces:
            self._vision.recognize(faces, operation)

    def apply_identity_merge(
        self, proposed: MemoryOperation, *, assets: OperationAssets
    ) -> MemoryOperationRecord:
        """Commit a host-confirmed binding; recognizer co-occurrence is insufficient."""
        change = proposed.identity
        assert change is not None
        first_id, second_id = change.identity_id, change.moved_ids[0]
        with translate_storage_errors("read identity binding"):
            restrained = self._store.identities.restrained_identities()
            plan = self._store.identities.identity_link_plan(
                first_id, second_id, allow_rejected_pair=True, preferred_identity=first_id
            )
        if {first_id, second_id} & restrained:
            raise RejectedOperation("unauthorized")
        if plan is None or plan.target_id != first_id:
            raise RejectedOperation("identity_binding_invalid")
        with translate_storage_errors("check an identity binding operation"):
            key = self._store.identities.identity_binding_operation_key(
                operation_key(proposed, recipe=IDENTITY_LINK_RECIPE), first_id, second_id
            )
        logged = StoredOperation(
            operation_key=key,
            intent=MemoryIntent.MERGE.value,
            trigger=MemoryTrigger.MANUAL.value,
            recipe=IDENTITY_LINK_RECIPE,
            operation_json=dump_operation(proposed),
            applied_at=datetime.now(timezone.utc),
        )
        expected: list[StoredMemory] | None = None
        memories: tuple[StoredMemory, ...] = ()
        embeddings: tuple[StoredEmbedding, ...] = ()
        if self._settings.index_speech:
            expected = []
            memories, embeddings = self.reindex_speech(
                plan.target_id,
                speaker_name=plan.name,
                previous_speaker_id=plan.source_id,
                operation=assets,
                expected=expected,
            )
        with self._write_lock, translate_storage_errors("link recognized identities"):
            linked = self._store.identities.link_identities(
                first_id,
                second_id,
                expected=plan,
                allow_rejected_pair=True,
                preferred_identity=first_id,
                memories=memories,
                embeddings=embeddings,
                projection_sources=expected,
                operation=logged,
            )
            if linked is None:
                raise RejectedOperation("duplicate")
            self._projection.drain()
        with translate_storage_errors("read an identity binding operation"):
            return operation_record(
                self._store.control.read_operations(operation_key=logged.operation_key)[0]
            )
