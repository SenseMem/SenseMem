"""End-to-end tests for SenseMem Duplex Studio FastAPI app and simulator scenarios."""

from __future__ import annotations

from fastapi.testclient import TestClient

from examples.duplex_studio.app import app


def test_studio_index_scenarios_and_reset() -> None:
    client = TestClient(app)
    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "SenseMem Duplex Studio" in res_index.text

    res_scenarios = client.get("/api/scenarios")
    assert res_scenarios.status_code == 200
    body = res_scenarios.json()
    ids = {item["id"] for item in body["scenarios"]}
    assert ids == {
        "kv_eviction_workshop",
        "belief_revision_lab",
        "concurrent_duplex_multitask",
        "robot_who_is_who_doa",
    }

    assert client.post("/api/session/reset").status_code == 200


def test_studio_ws_kv_eviction_workshop_and_zoom() -> None:
    client = TestClient(app)
    messages: list[dict[str, object]] = []
    with client.websocket_connect("/ws/studio") as ws:
        ws.send_json(
            {
                "mode": "simulator",
                "scenario_id": "kv_eviction_workshop",
                "pace_s": 0.15,
            }
        )
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg.get("kind") in {"scenario_complete", "error"}:
                break

    kinds = {m.get("kind") for m in messages}
    assert "error" not in kinds
    assert "scenario_complete" in kinds
    assert "standalone_event_sent" in kinds
    pageout_msgs = [
        str(m.get("content", "")) for m in messages if m.get("kind") == "standalone_event_sent"
    ]
    assert any("[SenseMem KV-PageOut]" in text for text in pageout_msgs)

    state = client.get("/api/session/state").json()
    metrics = state["metrics"]
    assert metrics["kv_evictions_triggered"] >= 1
    assert metrics["spans_sealed"] >= 1
    assert state["spans"]

    span_id = state["spans"][0]["span_id"]
    zoom = client.post(f"/api/spans/{span_id}/zoom")
    assert zoom.status_code == 200
    zoom_out = zoom.json()
    assert zoom_out["span_id"] == span_id
    assert zoom_out["lazy_plugin_count"] >= 1
    assert any("RACK B2" in str(v["text"]) for v in zoom_out["derived_views"])


def test_studio_ws_belief_revision_defers_and_retracts() -> None:
    client = TestClient(app)
    messages: list[dict[str, object]] = []
    with client.websocket_connect("/ws/studio") as ws:
        ws.send_json(
            {
                "mode": "simulator",
                "scenario_id": "belief_revision_lab",
                "pace_s": 0.15,
            }
        )
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg.get("kind") in {"scenario_complete", "error"}:
                break

    assert not any(m.get("kind") == "error" for m in messages)
    state = client.get("/api/session/state").json()
    metrics = state["metrics"]
    assert metrics["proactive_events_deferred"] >= 1
    assert metrics["proactive_events_flushed"] >= 1
    statuses = {c["status"] for c in state["claims"]}
    assert "retracted" in statuses
    assert "active" in statuses


def test_studio_ws_robot_who_is_who_doa() -> None:
    client = TestClient(app)
    messages: list[dict[str, object]] = []
    with client.websocket_connect("/ws/studio") as ws:
        ws.send_json(
            {
                "mode": "simulator",
                "scenario_id": "robot_who_is_who_doa",
                "pace_s": 0.1,
            }
        )
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg.get("kind") in {"scenario_complete", "error"}:
                break

    assert not any(m.get("kind") == "error" for m in messages)
    state = client.get("/api/session/state").json()
    label_values = [str(c["object_value"]) for c in state["claims"] if c["kind"] == "entity_label"]
    assert any("Alice" in val for val in label_values)
    assert any("Charlie" in val for val in label_values)
    assert any("Bob" in val for val in label_values)
    assert any(
        "David" in str(c["object_value"]) and c["status"] == "retracted" for c in state["claims"]
    )
    assert len(state["roster"]) >= 1
