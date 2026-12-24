"""Deterministic full-duplex scenarios executed against real SenseMem + local O5_5 WS."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import numpy as np
import websockets.asyncio.server as ws_server

from sensemem import EmbedTask, Modality, ModelInput
from sensemem.builtin_plugins.doa import synthesize_multichannel_tdoa
from sensemem.duplex import DuplexSessionConfig
from sensemem.models.minicpm_o5_realtime import DuplexUnitInput
from sensemem.plugin_abi import (
    MicArrayGeometry,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    StreamFrame,
    TriggerTier,
)

ROBOT_MIC_GEOMETRY = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
_ALICE_FACE_VEC = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
_BOB_FACE_VEC = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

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


def _speaker_band_wave(speaker_kind: int, *, samples: int = 4_000, sr: int = 16_000) -> np.ndarray:
    rng = np.random.default_rng(100 + speaker_kind)
    t = np.arange(samples, dtype=np.float64) / float(sr)
    base_freqs = (
        (180.0, 360.0, 540.0, 900.0),  # Alice: lower-mid harmonic profile
        (260.0, 780.0, 1560.0, 2340.0),  # Bob: bright mid-high harmonic profile
        (120.0, 240.0, 1200.0, 2800.0),  # Charlie: wide bass + high-band profile
    )[speaker_kind % 3]
    sig = np.zeros(samples, dtype=np.float64)
    for freq in base_freqs:
        sig += 0.12 * np.sin(2.0 * np.pi * freq * t)
    sig += 0.04 * rng.standard_normal(samples)
    return sig.astype(np.float32)


def build_robot_doa_unit(
    unit_index: int, *, mono_ns: int | None = None, wall_ns: int | None = None
) -> DuplexUnitInput:
    """Build a realistic 4-mic desktop-robot unit with TDOA audio and face detections."""
    alice_az = ROBOT_MIC_GEOMETRY.visual_azimuth_deg(0.85)  # ~ -31.5 deg (right in camera)
    bob_az = ROBOT_MIC_GEOMETRY.visual_azimuth_deg(0.15)  # ~ +31.5 deg (left in camera)
    charlie_az = 130.0  # off-screen behind robot

    if unit_index == 0:
        wave = _speaker_band_wave(0)
        az = alice_az
        detections: list[dict[str, object]] = [
            {
                "kind": "face",
                "embedding": _ALICE_FACE_VEC,
                "bbox": [0.78, 0.25, 0.92, 0.65],
                "mouth_activity": 0.92,
                "confidence": 0.95,
            }
        ]
    elif unit_index == 1:
        wave = _speaker_band_wave(1)
        az = bob_az
        detections = [
            {
                "kind": "face",
                "embedding": _BOB_FACE_VEC,
                "bbox": [0.08, 0.25, 0.22, 0.65],
                "mouth_activity": 0.90,
                "confidence": 0.94,
            }
        ]
    elif unit_index == 2:
        wave = _speaker_band_wave(2)
        az = charlie_az
        detections = [
            {
                "kind": "face",
                "embedding": _ALICE_FACE_VEC,
                "bbox": [0.78, 0.25, 0.92, 0.65],
                "mouth_activity": 0.05,
                "confidence": 0.93,
            },
            {
                "kind": "face",
                "embedding": _BOB_FACE_VEC,
                "bbox": [0.08, 0.25, 0.22, 0.65],
                "mouth_activity": 0.04,
                "confidence": 0.92,
            },
        ]
    else:
        wave = _speaker_band_wave(1 if unit_index % 2 == 0 else 0)
        az = bob_az if unit_index % 2 == 0 else alice_az
        detections = [
            {
                "kind": "face",
                "embedding": _ALICE_FACE_VEC,
                "bbox": [0.78, 0.25, 0.92, 0.65],
                "mouth_activity": 0.1,
                "confidence": 0.92,
            },
            {
                "kind": "face",
                "embedding": _BOB_FACE_VEC,
                "bbox": [0.08, 0.25, 0.22, 0.65],
                "mouth_activity": 0.1,
                "confidence": 0.92,
            },
        ]

    mc = synthesize_multichannel_tdoa(
        wave, ROBOT_MIC_GEOMETRY, az, noise_std=0.002, seed=unit_index + 7
    )
    now_mono = time.monotonic_ns() if mono_ns is None else mono_ns
    now_wall = time.time_ns() if wall_ns is None else wall_ns
    face_frame = StreamFrame(
        stream_id="studio-robot-doa",
        channel_id="face.detections",
        mono_ns=now_mono,
        mono_end_ns=now_mono + 250_000_000,
        wall_utc_ns=now_wall,
        media_type="sensor/face_detections",
        payload=json.dumps({"detections": detections}).encode("utf-8"),
        metadata={"detections": detections, "unit_index": unit_index},
    )
    return DuplexUnitInput(
        unit_index=unit_index,
        audio_pcm_f32=mc[:, 0].astype("<f4").tobytes(),
        multichannel_audio_pcm_f32=mc.astype("<f4").tobytes(),
        audio_channels=4,
        mic_geometry=ROBOT_MIC_GEOMETRY,
        head_yaw_deg=0.0,
        video_frames_jpeg=(_FRAME_PLACEHOLDER,),
        sensor_frames=(face_frame,),
        mono_ns=now_mono,
        wall_utc_ns=now_wall,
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
            ("Robot 4-mic + cam, unit 0", "Alice (-31.5 deg, in-FoV): 'Hi, I am Alice.'"),
            (
                "Robot 4-mic + cam, unit 1",
                "Bob (+31.5 deg, in-FoV) speaks while Alice stays silent",
            ),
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
    conn: ws_server.ServerConnection, events: Sequence[dict[str, object]], pause_s: float = 0.015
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
        tool_results: dict[str, dict[str, object]] = {}
        async for raw in conn:
            msg = json.loads(raw)
            msg_type = msg.get("type")
            if msg_type == "session.close":
                return
            if msg_type == "input.standalone_event":
                await on_wire_note("standalone", str(msg.get("content", "")))
                continue
            if msg_type == "input.tool_result":
                tc_id = str(msg.get("tool_call_id", ""))
                raw_content = str(msg.get("content", ""))
                try:
                    parsed = json.loads(raw_content)
                    if isinstance(parsed, dict):
                        tool_results[tc_id] = parsed
                except json.JSONDecodeError:
                    pass
                await on_wire_note(f"tool_result:{tc_id}", raw_content)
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
                tool_results,
            )
            await conn.send(json.dumps({"type": "response.unit.committed", "unit_index": u}))

    return handler


async def _dispatch_scenario_unit(
    conn: ws_server.ServerConnection,
    scenario_id: str,
    u: int,
    find_first_span_id: Callable[[], str | None],
    find_target_claim_id: Callable[[], str | None],
    on_trigger_contradiction: Callable[[], Awaitable[None]],
    tool_results: dict[str, dict[str, object]],
) -> None:
    if scenario_id == "kv_eviction_workshop":
        await _handle_workshop_unit(conn, u, find_first_span_id)
    elif scenario_id == "belief_revision_lab":
        await _handle_revision_unit(conn, u, find_target_claim_id, on_trigger_contradiction)
    elif scenario_id == "robot_who_is_who_doa":
        await _handle_robot_doa_unit(conn, u, tool_results)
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


def _extract_probe_entry(
    tool_results: dict[str, dict[str, object]],
    probe_call_id: str,
    *,
    prefer_off_screen: bool = False,
) -> tuple[str | None, str | None]:
    raw_roster = tool_results.get(probe_call_id, {}).get("roster")
    if not isinstance(raw_roster, list):
        return None, None
    entries = [row for row in raw_roster if isinstance(row, dict)]
    if prefer_off_screen:
        off = [row for row in entries if row.get("in_fov") is False and row.get("voice_cluster_id")]
        if off:
            return None, str(off[0]["voice_cluster_id"])
        for row in entries:
            if row.get("voice_cluster_id") and not row.get("face_cluster_id"):
                return None, str(row["voice_cluster_id"])
    for row in entries:
        face_id = row.get("face_cluster_id")
        voice_id = row.get("voice_cluster_id")
        if face_id and voice_id:
            return str(face_id), str(voice_id)
    if entries:
        f_id = entries[0].get("face_cluster_id")
        v_id = entries[0].get("voice_cluster_id")
        return (str(f_id) if f_id else None), (str(v_id) if v_id else None)
    return None, None


async def _handle_robot_doa_unit(
    conn: ws_server.ServerConnection,
    u: int,
    tool_results: dict[str, dict[str, object]],
) -> None:
    if u == 0:
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Running 4-mic DoA and lazy Face/Voice/DoA probe for unit 0."),
                _tool_event(
                    u,
                    "tc_doa_u0",
                    "doa_localize",
                    {"unit_start": 0, "unit_end": 0, "max_sources": 2},
                ),
                _tool_event(
                    u,
                    "tc_id_probe_u0",
                    "identity_probe",
                    {"unit_start": 0, "unit_end": 0, "cues": ["face", "voice", "doa"]},
                ),
                *_spoken_turn(u, "Let me check who is speaking on the right."),
            ],
        )
    elif u == 1:
        alice_face, alice_voice = _extract_probe_entry(tool_results, "tc_id_probe_u0")
        bind_alice_args: dict[str, object] = {
            "target_id": alice_face or "face_cluster_0",
            "display_name": "Alice",
            "confidence": 0.94,
        }
        if alice_voice:
            bind_alice_args["voice_cluster_id"] = alice_voice
        await _send_batch(
            conn,
            [
                *_think_turn(u, "Binding Alice from unit 0 probe; probing speaker on the left."),
                _tool_event(u, "tc_id_bind_alice", "identity_bind", bind_alice_args),
                _tool_event(
                    u,
                    "tc_doa_u1",
                    "doa_localize",
                    {"unit_start": 1, "unit_end": 1, "max_sources": 2},
                ),
                _tool_event(
                    u,
                    "tc_id_probe_u1",
                    "identity_probe",
                    {"unit_start": 1, "unit_end": 1, "cues": ["face", "voice", "doa"]},
                ),
                *_spoken_turn(u, "Nice to meet you, Alice. Checking the second speaker now."),
            ],
        )
    elif u == 2:
        bob_face, bob_voice = _extract_probe_entry(tool_results, "tc_id_probe_u1")
        bind_bob_args: dict[str, object] = {
            "target_id": bob_face or "face_cluster_1",
            "display_name": "David",
            "confidence": 0.80,
        }
        if bob_voice:
            bind_bob_args["voice_cluster_id"] = bob_voice
        await _send_batch(
            conn,
            [
                *_think_turn(
                    u,
                    "Speech behind the robot (+130 deg, off-screen); binding unit 1 speaker "
                    "and probing unit 2 cues.",
                ),
                _tool_event(u, "tc_id_bind_david_wrong", "identity_bind", bind_bob_args),
                _tool_event(
                    u,
                    "tc_doa_u2",
                    "doa_localize",
                    {"unit_start": 2, "unit_end": 2, "max_sources": 2},
                ),
                _tool_event(
                    u,
                    "tc_id_probe_u2",
                    "identity_probe",
                    {"unit_start": 2, "unit_end": 2, "cues": ["face", "voice", "doa"]},
                ),
                *_spoken_turn(u, "Hi David. Also I heard someone behind me; checking who."),
            ],
        )
    elif u == 3:
        _, charlie_voice = _extract_probe_entry(
            tool_results, "tc_id_probe_u2", prefer_off_screen=True
        )
        await _send_batch(
            conn,
            [
                _tool_event(
                    u,
                    "tc_id_bind_charlie",
                    "identity_bind",
                    {
                        "target_id": charlie_voice or "voice_cluster_2",
                        "display_name": "Charlie",
                        "confidence": 0.91,
                    },
                ),
                *_spoken_turn(u, "Got it, Charlie is behind me to the left-rear."),
            ],
        )
    elif u == 4:
        wrong_res = tool_results.get("tc_id_bind_david_wrong", {})
        wrong_ids = wrong_res.get("claim_ids")
        target_ids = (
            [str(cid) for cid in wrong_ids] if isinstance(wrong_ids, list) and wrong_ids else []
        )
        bob_face, _ = _extract_probe_entry(tool_results, "tc_id_probe_u1")
        events: list[dict[str, object]] = [
            *_think_turn(u, "User corrected David -> Bob; executing ClaimGraph BFS rollback."),
        ]
        if target_ids:
            events.append(
                _tool_event(
                    u,
                    "tc_id_correct_bob",
                    "identity_correct",
                    {
                        "target_id": bob_face or "face_cluster_1",
                        "wrong_claim_ids": target_ids,
                        "replacement_name": "Bob",
                        "reason": "user_correction_not_david",
                    },
                )
            )
        events.extend(_spoken_turn(u, "Sorry about that, Bob. I corrected your name in memory."))
        await _send_batch(conn, events)
    elif u == 5:
        await _send_batch(
            conn,
            [
                _tool_event(u, "tc_id_roster", "sensemem_entity_graph", {"limit": 10}),
                *_spoken_turn(u, "Roster synced for Alice, Bob, and off-screen Charlie."),
            ],
        )
