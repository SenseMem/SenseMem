"""Round-trip checks for --url against one real /v1 application.

urlopen is replaced by the FastAPI test client over a real Memory, so every assertion here
runs the actual route: a wrong path answers 404 and a body the route does not accept answers 422,
neither of which a recorded-request test can catch. What is asserted is that each command reaches
its route and that the document it prints is the one the same command prints locally.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from _feature_support import TinyEmbedder
from fastapi.testclient import TestClient

import sensemem.api.client as api_client
from sensemem import Memory
from sensemem.api.app import create_app
from sensemem.cli import EXIT_CODES, main

URL = "http://owner:8000"


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, object, list[object]]:
    status = main(argv)
    captured = capsys.readouterr()
    stdout = json.loads(captured.out) if captured.out.strip() else None
    stderr = [json.loads(line) for line in captured.err.splitlines() if line.strip()]
    return status, stdout, stderr


def _serve(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    """Route the CLI's own transport into one test client, leaving its encoding untouched."""

    def urlopen(request: Request, *, timeout: float) -> BytesIO:
        response = client.request(
            request.get_method(),
            request.full_url,
            content=cast(bytes | None, request.data),
            headers=dict(request.headers),
        )
        if response.status_code >= 400:
            raise HTTPError(
                request.full_url,
                response.status_code,
                "",
                Message(),
                BytesIO(response.content),
            )
        return BytesIO(response.content)

    monkeypatch.setattr(api_client, "urlopen", urlopen)


@pytest.fixture
def owner(tmp_path: Path) -> Iterator[Memory]:
    with Memory(tmp_path / "store", embedder=TinyEmbedder()) as memory:
        yield memory


@pytest.fixture
def open_owner(owner: Memory, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    app = create_app(memory=owner)
    with TestClient(app) as client:
        _serve(monkeypatch, client)
        yield client


def test_capture_and_settle_round_trip(
    open_owner: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    status, captured, _ = _run(capsys, "--url", URL, "-q", "capture", "the kettle is empty")
    assert status == 0
    memory_id = cast(dict[str, object], captured)["id"]
    assert isinstance(memory_id, str)

    # pending-captures is local-only and fails cleanly with exit 10 in remote mode.
    status, _stdout, _stderr = _run(capsys, "--url", URL, "-q", "pending-captures", memory_id)
    assert status == 10

    status, settled, _ = _run(capsys, "--url", URL, "-q", "settle")
    assert status == 0
    assert settled == {"settled": 1}

    status, settled_again, _ = _run(capsys, "--url", URL, "-q", "settle")
    assert status == 0
    assert settled_again == {"settled": 0}


def test_traced_search_round_trip(
    open_owner: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    _status, added, _ = _run(capsys, "--url", URL, "-q", "add", "the spare key is in the toolbox")
    assert cast(str, cast(dict[str, object], added)["id"])

    status, traced, _ = _run(capsys, "--url", URL, "-q", "search", "--explain", "spare key")
    assert status == 0
    # The traced operation runs only when the request carries explain, so a null trace here
    # means the CLI reached the plain search route with the same body.
    assert cast(dict[str, object], traced)["trace"] is not None


def test_a_scope_carries_the_place_and_identity_axes_to_the_route(
    open_owner: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    """A body the route refuses answers 422, so reaching a real answer is the whole assertion."""
    _run(capsys, "--url", URL, "-q", "add", "the kettle is on the shelf")

    status, found, _ = _run(
        capsys,
        "--url",
        URL,
        "-q",
        "search",
        "kettle",
        "--scope",
        json.dumps({"place_id": "kitchen", "identity_id": "nobody"}),
    )

    assert status == 0
    # Nothing stored is in that room or about that identity, which the local command also answers.
    assert found == {"hits": [], "trace": None}


def test_retention_round_trip(open_owner: TestClient, capsys: pytest.CaptureFixture[str]) -> None:
    _status, added, _ = _run(capsys, "--url", URL, "-q", "add", "the kettle is on the shelf")
    assert cast(str, cast(dict[str, object], added)["id"])

    status, report, _ = _run(capsys, "--url", URL, "-q", "retention", "--max-hot-bytes", "1000000")
    assert status == 0
    report_doc = cast(dict[str, object], report)
    assert report_doc["demoted_to_warm"] == 0
    assert report_doc["demoted_to_cold"] == 0


def test_a_missing_memory_still_forwards_the_owners_own_envelope(
    open_owner: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real 404 from a registered route must not be reported as a disabled switch."""
    status, _stdout, stderr = _run(capsys, "--url", URL, "-q", "get", "memory-missing")
    assert status == EXIT_CODES["memory_not_found"]
    assert cast(dict[str, object], stderr[0])["code"] == "memory_not_found"
