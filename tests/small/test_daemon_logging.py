from __future__ import annotations

import logging

import pytest
import uvicorn

from mcp_memory import cli

pytestmark = pytest.mark.small


class _ClosableHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def close(self) -> None:
        self.closed = True
        super().close()


class _IdleServer:
    def __init__(self, _config: uvicorn.Config) -> None:
        pass

    async def serve(self) -> None:
        return None


def test_starting_the_web_server_keeps_daemon_log_handlers_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Log handlers set up before the web server still work once it exists. Python closes
    existing handlers when a library installs its own logging setup, which silently
    stopped daemon errors from reaching the stored log and its health alert.
    """
    handler = _ClosableHandler()

    def install_handler(_debug: bool, *, console_output: bool, source: str) -> None:
        logging.getLogger().addHandler(handler)

    monkeypatch.setattr(cli, "configure_global_daemon_logging", install_handler)
    monkeypatch.setattr(cli, "create_daemon_app", lambda **_options: object())
    monkeypatch.setattr(uvicorn, "Server", _IdleServer)

    try:
        cli._start_daemon(False, "127.0.0.1", 4242, internal_preflight_done=True)
        assert not handler.closed
    finally:
        logging.getLogger().removeHandler(handler)
