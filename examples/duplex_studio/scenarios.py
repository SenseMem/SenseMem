"""Deterministic full-duplex scenarios executed against real SenseMem + local O5_5 WS."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import websockets.asyncio.server as ws_server

from sensemem import EmbedTask, Modality, ModelInput
from sensemem.duplex import DuplexSessionConfig
from sensemem.models.minicpm_o5_realtime import DuplexUnitInput
from sensemem.plugin_abi import (
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

ALL_MODALITIES = frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO})
_FRAME_PLACEHOLDER = b"\xff\xd8\xff\xe0studio\xff\xd9"


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    id: str
    title: str
    description: str
    unit_count: int
    duplex_config: DuplexSessionConfig


SCENARIOS: dict[str, ScenarioSpec] = {
    "kv_eviction_workshop": ScenarioSpec(
        id="kv_eviction_workshop",
        title="Workshop KV page-out",
        description=(
            "Tool locations are stored early, pushed out of active KV context by "
            "subsequent audio and frames, recovered through a semantic KV-PageOut digest, "
            "and inspected with sensemem_zoom_span."
        ),
        unit_count=8,
        duplex_config=DuplexSessionConfig(
            stream_id="studio-kv-workshop",
            span_window_units=2,
            run_seal_plugins=False,
            enable_idle_backfill=True,
            kv_context_max_tokens=420,
            kv_context_low_tokens=200,
            kv_audio_tokens_per_unit=60,
            kv_tokens_per_video_unit=60,
            kv_system_prompt_tokens=40,
            kv_defer_while_speaking=True,
        ),
    ),
    "belief_revision_lab": ScenarioSpec(
        id="belief_revision_lab",
        title="Live belief revision",
        description=(
            "An earlier badge location is contradicted during active speech. The proactive "
            "alert defers until turn_eos, then sensemem_correct_claim retracts the stale claim "
            "and activates the replacement."
        ),
        unit_count=6,
        duplex_config=DuplexSessionConfig(
            stream_id="studio-belief-revision",
            span_window_units=2,
            run_seal_plugins=False,
            enable_idle_backfill=True,
            kv_context_max_tokens=900,
            kv_context_low_tokens=500,
            kv_audio_tokens_per_unit=40,
            kv_tokens_per_video_unit=40,
            kv_system_prompt_tokens=40,
            proactive_listening_threshold=0.45,
            proactive_speaking_threshold=0.80,
            proactive_cooldown_units=1,
        ),
    ),
    "concurrent_duplex_multitask": ScenarioSpec(
        id="concurrent_duplex_multitask",
        title="Concurrent duplex multitask",
        description=(
            "Spoken replies continue without stalling while slow background memory lookups "
            "run, non-spoken budget limits trigger, and listening-phase backfill executes."
        ),
        unit_count=6,
        duplex_config=DuplexSessionConfig(
            stream_id="studio-concurrent",
            span_window_units=2,
            run_seal_plugins=False,
            enable_idle_backfill=True,
            kv_context_max_tokens=900,
            kv_context_low_tokens=500,
            kv_audio_tokens_per_unit=45,
            kv_tokens_per_video_unit=45,
            kv_system_prompt_tokens=40,
        ),
    ),
    "robot_who_is_who_doa": ScenarioSpec(
        id="robot_who_is_who_doa",
        title="Who-is-Who DoA lab",
        description=(
            "Desktop 4-mic circular array localizes Alice (-35 deg, in-FoV), Bob (+35 deg, "
            "in-FoV), and Charlie (+130 deg, off-screen behind robot) with zero pre-enrollment "
            "via async identity_probe, identity_bind, and identity_correct."
        ),
        unit_count=6,
        duplex_config=DuplexSessionConfig(
            stream_id="studio-robot-doa",
            span_window_units=2,
            run_seal_plugins=False,
            enable_idle_backfill=True,
            kv_context_max_tokens=900,
            kv_context_low_tokens=500,
            kv_audio_tokens_per_unit=45,
            kv_tokens_per_video_unit=45,
            kv_system_prompt_tokens=40,
        ),
    ),
}


class StudioEmbedder:
    """Lightweight deterministic embedder so simulator sessions run offline."""

    embedding_capabilities = ALL_MODALITIES
    embedding_model = "studio-offline-embed"
    embedding_space = "studio-offline-embed:6"
    embedding_dimension = 6

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            text = item.text.lower()
            vectors.append(
                (
                    1.0 if ("wrench" in text or "rack" in text or "torque" in text) else 0.15,
                    1.0 if ("key" in text or "toolbox" in text or "blue" in text) else 0.15,
                    1.0 if ("badge" in text or "drawer" in text or "desk" in text) else 0.15,
                    1.0 if ("meter" in text or "bench" in text or "calibration" in text) else 0.15,
                    1.0 if ("meeting" in text or "friday" in text or "lab" in text) else 0.15,
                    0.5,
                )
            )
        return tuple(vectors)

    def close(self) -> None:
        pass


class StudioLazyOCRPlugin:
    """Fast deterministic lazy_read_time plugin illustrating progressive span zoom-in."""

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="studio_lazy_ocr",
            version="1.0.0",
            capabilities=frozenset({"ocr_zoom"}),
            accepted_media_types=frozenset({"image/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="stream",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="ocr_text",
                    text=(
                        f"Span {plugin_input.span_id[:12]} frame scan: "
                        "RACK B2 [TORQUE WRENCH 40Nm] | BLUE TOOLBOX [SPARE KEY]"
                    ),
                    evidence_refs=(plugin_input.span_id,),
                ),
            )
        )

    def close(self) -> None:
        pass


def make_unit_pcm(unit_index: int, *, active: bool = True, samples: int = 800) -> bytes:
    amp = 0.35 if active else 0.01
    freq = 220.0 + (unit_index % 4) * 55.0
    return b"".join(
        struct.pack("<f", amp * math.sin(2.0 * math.pi * freq * i / samples))
        for i in range(samples)
    )


def build_unit(unit_index: int, *, active: bool = True) -> DuplexUnitInput:
    return DuplexUnitInput(
        unit_index=unit_index,
        audio_pcm_f32=make_unit_pcm(unit_index, active=active),
        video_frames_jpeg=(_FRAME_PLACEHOLDER,),
    )


def scene_caption(scenario_id: str, unit_index: int) -> tuple[str, str]:
    """Return `(label, visual_detail)` describing what the simulated camera sees."""
    frames: tuple[tuple[str, str], ...]
    if scenario_id == "kv_eviction_workshop":
        frames = (
            ("Bench camera, unit 0", "Torque wrench placed on rack B2"),
            ("Bench camera, unit 1", "Spare key placed inside blue toolbox"),
            ("Bench camera, unit 2", "Multimeter inspection on north bench"),
            ("Bench camera, unit 3", "Audio stream continues; active KV approaches limit"),
            ("Bench camera, unit 4", "Eviction threshold crossed; earlier units paged to L2"),
            ("Bench camera, unit 5", "User asks where the torque wrench was left"),
            ("Bench camera, unit 6", "Non-spoken recall and zoom inspect paged span"),
            ("Bench camera, unit 7", "Spoken answer grounded in L2 span and OCR zoom"),
        )
    elif scenario_id == "belief_revision_lab":
        frames = (
            ("Desk camera, unit 0", "Desk badge recorded inside drawer A"),
            ("Desk camera, unit 1", "User confirms drawer A holds access badge"),
            ("Desk camera, unit 2", "Assistant begins speaking summary of desk inventory"),
            ("Desk camera, unit 3", "Camera observes badge moved to drawer B mid-speech"),
            ("Desk camera, unit 4", "Speech ends (turn_eos); deferred contradiction flushes"),
            ("Desk camera, unit 5", "sensemem_correct_claim retracts drawer A claim"),
        )
    elif scenario_id == "robot_who_is_who_doa":
        frames = (
            ("Robot 4-mic + cam, unit 0", "Alice (-35 deg, in-FoV): 'Hi, I am Alice.'"),
            ("Robot 4-mic + cam, unit 1", "Bob (+35 deg, in-FoV) stays silent while Alice speaks"),
            (
                "Robot 4-mic + cam, unit 2",
                "Charlie (+130 deg, off-screen behind robot) asks a question",
            ),
            (
                "Robot 4-mic + cam, unit 3",
                "identity_probe isolates Charlie off-screen via DoA + voice",
            ),
            (
                "Robot 4-mic + cam, unit 4",
                "User corrects speaker label; identity_correct rolls back",
            ),
            ("Robot 4-mic + cam, unit 5", "Active Entity Roster confirms Alice, Bob, and Charlie"),
        )
    else:
        frames = (
            ("Lab camera, unit 0", "Calibration check initiated for meter M4"),
            ("Lab camera, unit 1", "Slow memory lookup dispatched in background"),
            ("Lab camera, unit 2", "Spoken reply streams without waiting on slow tool"),
            ("Lab camera, unit 3", "Non-spoken compute budget hits limit cleanly"),
            ("Lab camera, unit 4", "Background lookup result arrives and merges"),
            ("Lab camera, unit 5", "Listening turn executes idle backfill step"),
        )
    return frames[min(unit_index, len(frames) - 1)]


def _tool_event(unit: int, call_id: str, name: str, args: dict[str, object]) -> dict[str, object]:
    return {
        "type": "response.tool_call.done",
        "unit_index": unit,
        "tool_call_id": call_id,
        "call": {"name": name, "arguments": args},
    }


def _spoken_turn(unit: int, text: str, *, reason: str = "turn_eos") -> list[dict[str, object]]:
    return [
        {
            "type": "response.spoken.delta",
            "unit_index": unit,
            "steps": [{"kind": "text", "text": text}],
        },
        {
            "type": "response.spoken.end",
            "unit_index": unit,
            "reason": reason,
            "full_text": text,
        },
    ]


def _think_turn(unit: int, text: str) -> list[dict[str, object]]:
    return [
        {"type": "response.think.begin", "unit_index": unit},
        {
            "type": "response.think.delta",
            "unit_index": unit,
            "steps": [{"kind": "text", "text": text}],
        },
        {"type": "response.think.end", "unit_index": unit, "full_text": text},
    ]


async def _send_batch(
    conn: ws_server.ServerConnection, events: Sequence[dict[str, object]], pause_s: float = 0.08
) -> None:
    for event in events:
        await conn.send(json.dumps(event, ensure_ascii=False))
        await asyncio.sleep(pause_s)


def make_simulator_handler(
    scenario_id: str,
    on_wire_note: Callable[[str, str], Awaitable[None]],
    *,
    find_target_claim_id: Callable[[], str | None],
    find_first_span_id: Callable[[], str | None],
    on_trigger_contradiction: Callable[[], Awaitable[None]],
) -> Callable[[ws_server.ServerConnection], Awaitable[None]]:
    """Build a local WebSocket server speaking official O5_5 FC duplex events."""

    async def handler(conn: ws_server.ServerConnection) -> None:
        init_msg = json.loads(await conn.recv())
        if init_msg.get("type") != "session.init":
            return
        await conn.send(
            json.dumps(
                {
                    "type": "session.created",
                    "session_id": f"sim_{scenario_id}_{int(time.time())}",
                    "session_config": {"fc_duplex": True, "mode": "omni"},
                }
            )
        )
        unit_counter = 0
        async for raw in conn:
            msg = json.loads(raw)
            msg_type = msg.get("type")
            if msg_type == "session.close":
                return
            if msg_type == "input.standalone_event":
                await on_wire_note("standalone", str(msg.get("content", "")))
                continue
            if msg_type == "input.tool_result":
                await on_wire_note(
                    f"tool_result:{msg.get('tool_call_id', '')}", str(msg.get("content", ""))
                )
                continue
            if msg_type != "input.append":
                continue

            u = unit_counter
            unit_counter += 1
            await conn.send(
                json.dumps(
                    {
                        "type": "response.unit.started",
                        "unit_index": u,
                        "input_id": f"unit_{u:06d}",
                    }
                )
            )
            await _dispatch_scenario_unit(
                conn,
                scenario_id,
                u,
                find_first_span_id,
                find_target_claim_id,
                on_trigger_contradiction,
            )
            await conn.send(json.dumps({"type": "response.unit.committed", "unit_index": u}))

    return handler


async def _dispatch_scenario_unit(
    conn: ws_server.ServerConnection,
    scenario_id: str,
    u: int,
    find_first_span_id: Callable[[], str | None],
    find_target_claim_id: Callable[[str], str | None],
    on_trigger_contradiction: Callable[[str], Awaitable[None]],
) -> None:
    if scenario_id == "kv_eviction_workshop":
        await _handle_workshop_unit(conn, u, find_first_span_id)
    elif scenario_id == "belief_revision_lab":
        await _handle_revision_unit(conn, u, find_target_claim_id, on_trigger_contradiction)
    elif scenario_id == "robot_who_is_who_doa":
        await _handle_robot_doa_unit(conn, u)
    else:
        await _handle_concurrent_unit(conn, u)


async def _handle_workshop_unit(
    conn: ws_server.ServerConnection,
    u: int,
    find_first_span_id: Callable[[], str | None],
) -> None:
    if u == 0:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "User placed torque wrench on rack B2. Save grounded fact."),
                _tool_event(
                    u,
                    "tc_wrench",
                    "sensemem_remember",
                    {"content": "Torque wrench is on rack B2.", "unit_index": 0},
                ),
                *_spoken_turn(u, "Noted. The torque wrench is on rack B2."),
            ],
        )
    elif u == 1:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Spare key recorded inside blue toolbox."),
                _tool_event(
                    u,
                    "tc_key",
                    "sensemem_remember",
                    {"content": "Spare key is inside the blue toolbox.", "unit_index": 1},
                ),
                *_spoken_turn(u, "Got it. Spare key is in the blue toolbox."),
            ],
        )
    elif u == 2:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Continuing inspection on north bench."),
                _tool_event(
                    u,
                    "tc_meter",
                    "sensemem_remember",
                    {"content": "Multimeter M4 is on the north bench.", "unit_index": 2},
                ),
                *_spoken_turn(u, "Checking multimeter M4 on the north bench now."),
            ],
        )
    elif u == 3:
        await _send_batch(
            conn,
            [
                *_spoken_turn(
                    u,
                    "Calibration sweep is running across channels one through four.",
                    reason="slot_end",
                )
            ],
        )
    elif u == 4:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Earlier units approaching KV eviction watermark."),
                *_spoken_turn(u, "Everything on the north bench is within tolerance."),
            ],
        )
    elif u == 5:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Query targets torque wrench from evicted units. Search L2."),
                _tool_event(
                    u,
                    "tc_recall_wrench",
                    "sensemem_recall",
                    {"query": "torque wrench rack B2", "limit": 4},
                ),
            ],
        )
    elif u == 6:
        span_id = find_first_span_id()
        if span_id:
            await _send_batch(
                conn,
                [
                    *_think_turn(u, f"Zooming paged span {span_id} with lazy OCR plugin."),
                    _tool_event(
                        u,
                        "tc_zoom_wrench",
                        "sensemem_zoom_span",
                        {"span_id": span_id, "run_lazy_plugins": True},
                    ),
                ],
            )
    elif u == 7:
        await _send_batch(
            conn,
            [
                *_spoken_turn(
                    u,
                    "You left the torque wrench on rack B2. I verified the paged span.",
                )
            ],
        )


async def _handle_revision_unit(
    conn: ws_server.ServerConnection,
    u: int,
    find_target_claim_id: Callable[[], str | None],
    on_trigger_contradiction: Callable[[], Awaitable[None]],
) -> None:
    if u == 0:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Initial observation: desk badge stored in drawer A."),
                _tool_event(
                    u,
                    "tc_badge_a",
                    "sensemem_remember",
                    {"content": "My desk badge is in drawer A.", "unit_index": 0},
                ),
                *_spoken_turn(u, "Saved. Your desk badge is in drawer A."),
            ],
        )
    elif u == 2:
        await _send_batch(
            conn,
            [
                {
                    "type": "response.spoken.delta",
                    "unit_index": u,
                    "steps": [{"kind": "text", "text": "Reviewing your desk inventory now, "}],
                }
            ],
        )
    elif u == 3:
        await on_trigger_contradiction()
        await _send_batch(
            conn,
            [
                {
                    "type": "response.spoken.delta",
                    "unit_index": u,
                    "steps": [{"kind": "text", "text": "including your access badge."}],
                }
            ],
        )
    elif u == 4:
        await _send_batch(
            conn,
            [
                {
                    "type": "response.spoken.end",
                    "unit_index": u,
                    "reason": "turn_eos",
                    "full_text": "Reviewing your desk inventory now, including your access badge.",
                },
                *_think_turn(u, "Contradiction alert arrived after turn_eos. Revising claim."),
            ],
        )
    elif u == 5:
        target = find_target_claim_id()
        if target:
            await _send_batch(
                conn,
                [
                    _tool_event(
                        u,
                        "tc_correct_badge",
                        "sensemem_correct_claim",
                        {
                            "target_claim_ids": [target],
                            "reason": "visual_contradiction_unit_3",
                            "replacement_note": "My desk badge is now in drawer B.",
                        },
                    ),
                    *_spoken_turn(
                        u,
                        "Wait, I see your desk badge in drawer B now. I updated my memory.",
                    ),
                ],
            )
        else:
            await _send_batch(
                conn,
                [*_spoken_turn(u, "Your desk badge is now in drawer B.")],
            )


async def _handle_concurrent_unit(conn: ws_server.ServerConnection, u: int) -> None:
    if u == 0:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Starting meter M4 check and saving session note."),
                _tool_event(
                    u,
                    "tc_m4",
                    "sensemem_remember",
                    {"content": "Meter M4 calibration scheduled Friday.", "unit_index": 0},
                ),
                *_spoken_turn(u, "Calibration check started."),
            ],
        )
    elif u == 1:
        await _send_batch(
            conn,
            [
                _tool_event(
                    u,
                    "tc_slow_archive",
                    "archive_slow_lookup",
                    {"topic": "meter M4 calibration history"},
                ),
                {
                    "type": "response.spoken.delta",
                    "unit_index": u,
                    "steps": [{"kind": "text", "text": "Checking the archive in parallel "}],
                },
            ],
        )
    elif u == 2:
        await _send_batch(
            conn,
            [
                {
                    "type": "response.spoken.delta",
                    "unit_index": u,
                    "steps": [{"kind": "text", "text": "while we keep talking smoothly."}],
                },
                {
                    "type": "response.spoken.end",
                    "unit_index": u,
                    "reason": "turn_eos",
                    "full_text": "Checking the archive in parallel while we keep talking smoothly.",
                },
            ],
        )
    elif u == 3:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Attempting deep multi-hop check under strict budget."),
                {"type": "response.non_spoken.end", "unit_index": u, "reason": "budget_reached"},
                *_spoken_turn(u, "Still here. Continuing while the lookup finishes."),
            ],
        )
    elif u == 5:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Inspecting entity clusters on listening window."),
                _tool_event(u, "tc_ent_graph", "sensemem_entity_graph", {"limit": 10}),
                *_spoken_turn(u, "All background records are synced."),
            ],
        )


async def _handle_robot_doa_unit(conn: ws_server.ServerConnection, u: int) -> None:
    if u == 0:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Voice at -35 deg aligns with left face; binding Alice."),
                _tool_event(
                    u,
                    "tc_id_bind_alice",
                    "identity_bind",
                    {
                        "target_id": "face_cluster_0",
                        "voice_cluster_id": "voice_cluster_0",
                        "display_name": "Alice",
                        "confidence": 0.94,
                    },
                ),
                *_spoken_turn(u, "Nice to meet you, Alice."),
            ],
        )
    elif u == 2:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "DoA detected speech at +130 deg behind the robot (off-screen)."),
                _tool_event(u, "tc_id_probe", "identity_probe", {"cues": ["face", "voice", "doa"]}),
                *_spoken_turn(u, "I heard someone behind me; let me check who is speaking."),
            ],
        )
    elif u == 3:
        await _send_batch(
            conn,
            [
                _tool_event(
                    u,
                    "tc_id_bind_charlie",
                    "identity_bind",
                    {
                        "target_id": "voice_cluster_2",
                        "display_name": "Charlie",
                        "confidence": 0.91,
                    },
                ),
                *_spoken_turn(u, "Got it, Charlie is behind me to the left-rear."),
            ],
        )
    elif u == 5:
        await _send_batch(
            conn,
            [
                _tool_event(u, "tc_id_roster", "sensemem_entity_graph", {"limit": 10}),
                *_spoken_turn(u, "Roster synced for Alice, Bob, and off-screen Charlie."),
            ],
        )
