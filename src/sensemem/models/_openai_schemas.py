"""Strict wire shapes; reference and evidence semantics remain locally validated."""

from collections.abc import Mapping
from typing import Literal, cast

from sensemem.models._answer_output import _Envelope

SchemaName = Literal[
    "formation",
    "vision",
    "consolidation",
    "recall_plan",
    "media_selection",
    "answer",
    "event_segmentation",
]


def _object_schema(properties: dict[str, object]) -> dict[str, object]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _array_schema(item_schema: dict[str, object]) -> dict[str, object]:
    return {"type": "array", "items": item_schema}


def _nullable_schema(schema: dict[str, object]) -> dict[str, object]:
    return {"anyOf": [schema, {"type": "null"}]}


def _formation_proposal_schema(*, witnessed: bool) -> dict[str, object]:
    fields: dict[str, object] = {
        "kind": {
            "type": "string",
            "enum": ["event", "entity", "affect", "state", "relation", "trait"],
        },
        "content": {"type": "string"},
        "confidence": {"type": "number"},
        "subject": {"type": ["string", "null"]},
        "predicate": {"type": ["string", "null"]},
        "value": {"type": ["string", "null"]},
        "valid_from": {"type": ["string", "null"]},
        "valid_until": {"type": ["string", "null"]},
        "spatial": _nullable_schema(
            _object_schema(
                {
                    "frame_id": {"type": "string"},
                    "anchor": {"type": "string", "enum": ["observer", "subject"]},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "orientation_xyzw": _nullable_schema(_array_schema({"type": "number"})),
                    "position_uncertainty_m": {"type": ["number", "null"]},
                }
            )
        ),
        "cue_modality": {
            "type": ["string", "null"],
            "enum": ["text", "image", "video", "audio", None],
        },
        "valence": {"type": ["number", "null"]},
        "arousal": {"type": ["number", "null"]},
    }
    if witnessed:
        fields["evidence_observation_ids"] = _array_schema({"type": "string"})
        fields["local_id"] = {"type": ["string", "null"]}
    variants = []
    for kind in (
        ["event", "entity", "affect", "state", "relation", "trait"]
        if witnessed
        else ["event", "entity", "state", "relation", "trait"]
    ):
        properties = dict(fields)
        properties["kind"] = {"type": "string", "enum": [kind]}
        if witnessed and kind in {"affect", "relation"}:
            properties["affect_witnesses"] = _array_schema(
                _object_schema(
                    {
                        "source_id": {"type": "string"},
                        "reporter": {"type": "string"},
                        "quote": {"type": "string"},
                    }
                )
            )
        if witnessed and kind == "relation":
            properties["affect_link"] = _nullable_schema(
                _object_schema(
                    {
                        "affect_id": {"type": "string"},
                        "role": {"type": "string", "enum": ["target", "elicitor"]},
                        "object_ref": _object_schema(
                            {
                                "memory_id": {"type": ["string", "null"]},
                                "identity_id": {"type": ["string", "null"]},
                            }
                        ),
                        "polarity": {"type": "string", "enum": ["affirmed", "denied"]},
                    }
                )
            )
        if kind != "affect":
            for key in ("cue_modality", "valence", "arousal"):
                properties.pop(key)
        else:
            properties["cue_modality"] = {
                "type": "string",
                "enum": ["text", "image", "video", "audio"],
            }
            properties["valence"] = {"type": "number"}
            properties["arousal"] = {"type": "number"}
        for key in (
            (() if kind == "event" else ("subject",))
            + (("predicate", "value") if kind in {"state", "relation", "trait"} else ())
            + (("value",) if kind == "affect" else ())
        ):
            properties[key] = {"type": "string"}
        variants.append(_object_schema(properties))
    return {"anyOf": variants}


def response_schema(name: SchemaName) -> dict[str, object]:
    """Return a fresh schema so callers cannot mutate another request's contract."""
    if name == "formation":
        return _object_schema(
            {
                "items": _array_schema(
                    _object_schema(
                        {
                            "observation_id": {"type": "string"},
                            "proposals": _array_schema(_formation_proposal_schema(witnessed=True)),
                        }
                    )
                )
            }
        )
    if name == "vision":
        return _object_schema({"descriptions": _array_schema({"type": "string"})})
    if name == "event_segmentation":
        return _object_schema(
            {
                "events": _array_schema(
                    _object_schema(
                        {
                            "end_chunk": {"type": "integer", "minimum": 1},
                            "summary": {"type": "string", "minLength": 1, "maxLength": 16_384},
                            "complete": {"type": "boolean"},
                        }
                    )
                )
            }
        )
    if name == "answer":
        return _answer_schema()
    if name == "media_selection":
        return _object_schema(
            {
                "requests": _array_schema(
                    _object_schema(
                        {
                            "media_index": {"type": "integer"},
                            "reason": {
                                "type": "string",
                                "enum": ["detail_missing", "conflicting_evidence"],
                            },
                        }
                    )
                )
            }
        )
    if name == "consolidation":
        return _object_schema(
            {
                "operations": _array_schema(
                    _object_schema(
                        {
                            "intent": {
                                "type": "string",
                                "enum": [
                                    "reinforce",
                                    "consolidate",
                                    "correct",
                                    "forget",
                                    "identify",
                                ],
                            },
                            "rationale": {"type": "string"},
                            "targets": _array_schema({"type": "integer"}),
                            "evidence": _array_schema({"type": "integer"}),
                            "proposal": _nullable_schema(
                                _formation_proposal_schema(witnessed=False)
                            ),
                            "claim": _nullable_schema(
                                _object_schema(
                                    {
                                        "identity_id": {"type": "string"},
                                        "name": {"type": ["string", "null"]},
                                        "relationship": {"type": ["string", "null"]},
                                    }
                                )
                            ),
                        }
                    )
                )
            }
        )
    return _object_schema(
        {
            "shape": {
                "type": "string",
                "enum": ["point", "set", "sequence", "entity", "composite"],
            },
            "steps": _array_schema(_recall_steps()),
        }
    )


def _inline_pydantic_schema(raw: Mapping[str, object]) -> dict[str, object]:
    """Normalize a Pydantic JSON schema into an inline, closed OpenAI strict wire schema."""
    raw_defs = raw.get("$defs")
    defs = (
        cast(Mapping[str, Mapping[str, object]], raw_defs) if isinstance(raw_defs, Mapping) else {}
    )

    def normalize(node: object) -> object:
        if isinstance(node, list):
            return [normalize(item) for item in node]
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            return normalize(defs[ref.removeprefix("#/$defs/")])
        result: dict[str, object] = {}
        for key, value in node.items():
            if key in ("$defs", "title"):
                continue
            if key == "const":
                result["enum"] = [value]
            else:
                result[key] = normalize(value)
        if result.get("type") == "object":
            properties = result.get("properties")
            if isinstance(properties, Mapping):
                result["required"] = list(properties)
            result["additionalProperties"] = False
        return result

    return cast(dict[str, object], normalize(raw))


def _answer_schema() -> dict[str, object]:
    return _inline_pydantic_schema(_Envelope.model_json_schema())


def _recall_steps() -> dict[str, object]:
    time: dict[str, object] = {
        "anyOf": [{"type": "string"}, _array_schema({"type": ["string", "null"]})]
    }
    filters = {
        "time": _nullable_schema(time),
        "modality": {"type": ["string", "null"], "enum": ["text", "image", "video", "audio", None]},
        "memory_type": {
            "type": ["string", "null"],
            "enum": ["episodic", "semantic", "procedural", None],
        },
    }
    max_rows = {"type": ["integer", "null"]}
    properties: dict[str, dict[str, object]] = {
        "similar": {"query": {"type": "string"}, "k": {"type": ["integer", "null"]}},
        "match": {
            **filters,
            "terms": _array_schema({"type": "string"}),
            "any_of": {"type": "boolean"},
            "max_rows": max_rows,
        },
        "window": {**filters, "time": time, "max_rows": max_rows},
        "neighbors": {
            "of": {"type": "string"},
            "before": {"type": ["integer", "null"]},
            "after": {"type": ["integer", "null"]},
            "max_rows": max_rows,
        },
        "entity": {"name": {"type": "string"}, "max_rows": max_rows},
    }
    return {
        "anyOf": [
            _object_schema({"op": {"type": "string", "enum": [op]}, **fields})
            for op, fields in properties.items()
        ]
    }
