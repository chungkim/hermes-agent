"""Screen placed in a sandbox (``bot_desktop.placement: container``): Google Chrome is THE browser when the
image has it, so the dock icon and the agent's browser (``browser.session_sandbox``) run one binary on one
profile; Playwright's Chromium stays the fallback for images without Chrome.

The real probe script runs here under bash, standing in for the sandbox exec.
"""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

from bots.desktop import sandbox_host

pytestmark = pytest.mark.platforms("posix")  # the probe is a POSIX shell script run inside the Linux sandbox


def _local_run_in(env, argv, *, child_env=None, user=None, timeout=30.0, stdin=None):
    """``streams.run_in`` executed on this host with the env the test gave the fake sandbox."""
    return subprocess.run(argv, env=env.extra_env, capture_output=True, timeout=timeout, check=False, input=stdin)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_host.streams, "run_in", _local_run_in)
    (tmp_path / "bin").mkdir()
    (tmp_path / "home").mkdir()
    env = SimpleNamespace(_bd_desktop_user=None, _bd_desktop_home=str(tmp_path / "home"))

    def configure(playwright=None):
        env.extra_env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path / "home"),
                         "PLAYWRIGHT_BROWSERS_PATH": str(playwright or tmp_path / "none")}
        return env

    return configure


def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_google_chrome_on_path_wins_over_playwright_chromium(tmp_path, sandbox):
    _exe(tmp_path / "pw" / "chromium-1243" / "chrome-linux64" / "chrome")
    chrome = _exe(tmp_path / "bin" / "google-chrome-stable")
    assert sandbox_host.chromium_executable(sandbox(tmp_path / "pw")) == str(chrome)


def test_google_chrome_alias_is_found_too(tmp_path, sandbox):
    chrome = _exe(tmp_path / "bin" / "google-chrome")
    assert sandbox_host.chromium_executable(sandbox()) == str(chrome)


def test_playwright_chromium_is_the_fallback_without_chrome(tmp_path, sandbox):
    pw = _exe(tmp_path / "pw" / "chromium-1243" / "chrome-linux64" / "chrome")
    assert sandbox_host.chromium_executable(sandbox(tmp_path / "pw")) == str(pw)


def test_no_browser_at_all_is_none(sandbox):
    if any(os.access(os.path.join(d, n), os.X_OK) for d in ("/usr/bin", "/bin")
           for n in sandbox_host._SANDBOX_CHROME_NAMES):
        pytest.skip("this host has a system Google Chrome on /usr/bin")
    if os.path.isdir("/opt/playwright"):
        pytest.skip("the probe also searches the host's /opt/playwright")
    assert sandbox_host.chromium_executable(sandbox()) is None
