"""vision_analyze: a size rejection triggers a bounded downscale-and-retry ladder, whatever the payload size.

Before, a rejection was retried once and only when the payload was over 5 MB, so an image under that which
a provider (or a proxy in front of it) still refused was never retried smaller.
"""

import itertools
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image

from tools.vision_tools import _is_image_size_error, vision_analyze_tool

MAX_RETRIES = 3  # tools.vision_tools._SIZE_RETRY_MAX_ATTEMPTS; not imported so the tests also run on a tree without it
SIZE_REJECTION = "HTTP 413: Payload Too Large"


def _response(text="a picture"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _noise_png(path, width, height):
    Image.frombytes("RGB", (width, height), os.urandom(width * height * 3)).save(path, format="PNG")


def _recording_llm(outcomes):
    """AsyncMock that snapshots the image URL at call time (a retry mutates the same message)."""
    sent = []
    pending = list(outcomes)

    async def fake(**kwargs):
        sent.append(kwargs["messages"][0]["content"][1]["image_url"]["url"])
        outcome = pending.pop(0) if pending else pending_default
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    pending_default = Exception(SIZE_REJECTION)
    return AsyncMock(side_effect=fake), sent


async def _analyze(path, llm):
    with patch("tools.vision_tools.async_call_llm", llm):
        return json.loads(await vision_analyze_tool(str(path), "describe", "test/model"))


@pytest.mark.asyncio
async def test_rejection_of_a_payload_under_five_megabytes_is_retried_smaller(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)  # ~2.5 MB of base64: above the embed budget, below the old 5 MB guard
    llm, sent = _recording_llm([Exception(SIZE_REJECTION), _response()])

    result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent) == 2
    assert len(sent[1]) <= len(sent[0]) // 2
    assert sent[1].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_ladder_keeps_shrinking_and_is_bounded(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([])  # the provider refuses every size

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert 2 <= len(sent) <= 1 + MAX_RETRIES
    assert all(len(later) < len(earlier) for earlier, later in itertools.pairwise(sent))


@pytest.mark.asyncio
async def test_payload_over_five_megabytes_first_retries_at_most_five_and_at_most_half(tmp_path):
    img = tmp_path / "big.png"
    _noise_png(img, 1500, 1300)  # ~7.8 MB of base64
    llm, sent = _recording_llm([Exception(SIZE_REJECTION), _response()])

    result = await _analyze(img, llm)

    assert result["success"] is True
    assert len(sent[0]) > 5 * 1024 * 1024
    assert len(sent[1]) <= 5 * 1024 * 1024  # the old retry target is still the ceiling
    assert len(sent[1]) <= len(sent[0]) // 2  # and a retry never asks for more than half of what was refused


@pytest.mark.asyncio
async def test_resize_that_reclaims_nothing_does_not_resend(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm, sent = _recording_llm([])

    async def no_progress(prepared, scale_info, **kwargs):
        return sent[0]  # as when Pillow is missing: the resize hands back the same image

    with patch("tools.vision_tools._resize_prepared", no_progress):
        result = await _analyze(img, llm)

    assert result["success"] is False
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_non_size_error_is_not_retried(tmp_path):
    img = tmp_path / "shot.png"
    _noise_png(img, 900, 700)
    llm = AsyncMock(side_effect=Exception("401 Unauthorized"))

    result = await _analyze(img, llm)

    assert result["success"] is False
    assert llm.call_count == 1


@pytest.mark.parametrize("message", ["connection reset by peer", "Connection refused", "proxy error: upstream unavailable"])
def test_transport_failures_are_not_mistaken_for_size_errors(message):
    assert not _is_image_size_error(Exception(message))
