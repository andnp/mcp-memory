from pathlib import Path

import pytest

from mcp_memory.management.runtime_log_service import RuntimeLogService, RuntimeLogServiceDependencies

pytestmark = pytest.mark.small


def _service(static_root: Path) -> RuntimeLogService:
    return RuntimeLogService(
        RuntimeLogServiceDependencies(
            db_manager=None,
            runtime_logs=None,
            workspace_id=None,
            dashboard_static_root=static_root,
            dashboard_dist_path=static_root / "dist" / "index.html",
            dashboard_asset_root=static_root / "dist" / "assets",
        )
    )


class TestDashboardHtmlLoading:
    def test_returns_none_when_react_bundle_is_not_built(self, tmp_path: Path) -> None:
        """A missing bundle must surface as None so the daemon can answer 503 instead of serving stale HTML."""
        assert _service(tmp_path).load_dashboard_html() is None

    def test_injects_base_href_into_built_bundle(self, tmp_path: Path) -> None:
        """The built React shell is served with a base href so nested dashboard routes load assets."""
        dist_root = tmp_path / "dist"
        dist_root.mkdir()
        shell = '<html><head></head><body><div id="root"></div></body></html>'
        (dist_root / "index.html").write_text(shell, encoding="utf-8")

        html = _service(tmp_path).load_dashboard_html()

        assert html is not None
        assert '<base href="/dashboard/">' in html
        assert '<div id="root"></div>' in html
