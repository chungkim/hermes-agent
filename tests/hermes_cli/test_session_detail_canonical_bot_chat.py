"""``GET /api/sessions/{id}`` reads a Bot Chat compression tip under the lineage's canonical identity.

Remote Desktop dials the legacy ``/api/ws`` transport and keys the Bot Chat tab by the compression tip;
the tab caption is the bot's name only while the stored row's title is the registry title
(``workspaceOwnerTitle``). A tip that never received the title carry (or got an auto title) must still
read back as the canonical Bot Chat; ordinary lineages and standalone sessions must be left alone.
"""

import pytest


class TestSessionDetailCanonicalBotChatIdentity:
    @pytest.fixture(autouse=True)
    def _client(self, _isolate_hermes_home):
        from starlette.testclient import TestClient

        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        self.client = TestClient(app)
        self.client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    @staticmethod
    def _lineage(root, tip, *, root_title, hidden=True, tip_title=None):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_messages, seed_session

        db = open_persistence(profile_scope())
        try:
            seed_session(db, root, "desktop", title=root_title, hidden=hidden or None)
            seed_messages(db, root, {"role": "user", "content": "hello"})
            db.sessions.end(root, "compression")
            seed_session(db, tip, "desktop", parent_session_id=root, title=tip_title, hidden=hidden or None)
            seed_messages(db, tip, {"role": "user", "content": "continued"})
        finally:
            db.close()

    def _detail(self, session_id):
        response = self.client.get(f"/api/sessions/{session_id}")
        assert response.status_code == 200, response.text
        return response.json()

    @pytest.mark.parametrize("tip_title", [None, "Fix Bot Chat tab title on remote Desktop"])
    def test_canonical_tip_reads_the_registry_title(self, tip_title):
        self._lineage("bc-root", "bc-tip", root_title="Bot Chat", tip_title=tip_title)

        row = self._detail("bc-tip")

        assert row["id"] == "bc-tip"
        assert row["title"] == "Bot Chat"
        assert row["root_title"] == "Bot Chat"
        assert row["_lineage_root_id"] == "bc-root"
        assert row["_lineage_ids"] == ["bc-root", "bc-tip"]

    def test_canonical_root_row_is_unchanged(self):
        self._lineage("bc-root2", "bc-tip2", root_title="Bot Chat")

        row = self._detail("bc-root2")

        assert row["title"] == "Bot Chat"
        assert "_lineage_root_id" not in row

    def test_ordinary_lineage_keeps_the_tips_own_title(self):
        self._lineage("ord-root", "ord-tip", root_title="Plan the launch",
                      hidden=False, tip_title="Launch plan v2")

        row = self._detail("ord-tip")

        assert row["title"] == "Launch plan v2"
        assert "root_title" not in row
        assert "_lineage_root_id" not in row

    def test_visible_root_with_the_registry_title_is_not_a_canonical_chat(self):
        """The registry chat is hidden by contract; a visible row that merely shares the title is not it."""
        self._lineage("vis-root", "vis-tip", root_title="Bot Chat", hidden=False, tip_title="Other")

        assert self._detail("vis-tip")["title"] == "Other"

    def test_standalone_session_is_unchanged(self):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_messages, seed_session

        db = open_persistence(profile_scope())
        try:
            seed_session(db, "solo", "desktop")
            seed_messages(db, "solo", {"role": "user", "content": "hi"})
        finally:
            db.close()

        row = self._detail("solo")

        assert not row.get("title")
        assert "_lineage_root_id" not in row
