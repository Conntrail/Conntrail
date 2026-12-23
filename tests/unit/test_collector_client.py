"""Tests for the shared CollectorClient's suggestion read method."""
from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest

from conntrail_client import CollectorClient


def _response(status: int, json_body=None) -> httpx.Response:
    request = httpx.Request("GET", "http://collector.test")
    return httpx.Response(status, json=json_body, request=request)


@pytest.mark.asyncio
async def test_get_gepa_suggestions_returns_body(monkeypatch):
    client = CollectorClient(base_url="http://collector.test")
    body = {"run_id": "run-1", "suggestions": [{"suggestion_id": "s-1"}]}
    mock_get = AsyncMock(return_value=_response(200, body))
    monkeypatch.setattr(client, "_get", mock_get)

    result = await client.get_gepa_suggestions("run-1")

    assert result == body
    mock_get.assert_awaited_once_with("/v1/gepa-suggestions", run_id="run-1")


@pytest.mark.asyncio
async def test_get_gepa_suggestions_returns_none_on_404(monkeypatch):
    client = CollectorClient(base_url="http://collector.test")
    monkeypatch.setattr(client, "_get", AsyncMock(return_value=_response(404)))
    assert await client.get_gepa_suggestions("missing") is None


@pytest.mark.asyncio
async def test_get_gepa_suggestions_raises_on_other_errors(monkeypatch):
    client = CollectorClient(base_url="http://collector.test")
    monkeypatch.setattr(client, "_get", AsyncMock(return_value=_response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_gepa_suggestions("run-1")


@pytest.mark.asyncio
async def test_get_recent_gepa_runs_returns_runs_list(monkeypatch):
    client = CollectorClient(base_url="http://collector.test")
    body = {"runs": [{"run_id": "run-2"}, {"run_id": "run-1"}]}
    mock_get = AsyncMock(return_value=_response(200, body))
    monkeypatch.setattr(client, "_get", mock_get)

    result = await client.get_recent_gepa_runs(limit=5)

    assert result == body["runs"]
    mock_get.assert_awaited_once_with("/v1/gepa-runs", limit=5)
