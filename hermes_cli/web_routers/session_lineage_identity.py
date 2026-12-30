"""Canonical Bot Chat identity for a compression segment's REST detail row.

A Bot Chat is the hidden session titled exactly ``CANONICAL_BOT_CHAT_TITLE`` on a bot's
profile; compression rotates it, so Desktop tabs are keyed by a later segment (the tip) while the title
that IS the identity sits on the lineage root. A tip that did not receive the title carry (a rotation
cut short, a repaired lineage) reads back as ``title: null`` -- and, once the titler has run on it, as
an auto-generated title -- so a Desktop that opens it by id (the remote ``/api/ws`` transport, which
does not map a segment to its owner the way the canonical local dial does) captions the tab
"Untitled session" instead of the bot's name.

The listing already states the rule for the tip-with-no-title case (``_project_compression_tips``,
#106165: the root's title stands in); this applies the same lineage view to the by-id detail read, for
the canonical Bot Chat only, so every client that resolves a segment by id sees the identity.
"""

import logging
from typing import Any

from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE

logger = logging.getLogger(__name__)


def apply_canonical_lineage_identity(store: Any, session: dict) -> dict:
    """Stamp ``title``/``root_title``/``_lineage_root_id``/``_lineage_ids`` from a canonical Bot Chat root.

    Only a compression CONTINUATION of a hidden root titled exactly the registry title is touched;
    every other row (standalone, ordinary chat lineage, the root itself) is returned unchanged.
    """
    session_id = session.get("id")
    if not session_id:
        return session
    try:
        lineage = store.lineage.lineage(session_id)
        if len(lineage) < 2 or lineage[0] == session_id:
            return session
        root = store.sessions.get(lineage[0])
    except Exception:
        # Presentation-only enrichment: a lineage read failure must not turn a found row into an error.
        logger.warning("canonical Bot Chat lineage read failed for %s", session_id, exc_info=True)
        return session
    if root is None or not root.hidden or (root.title or "").strip() != CANONICAL_BOT_CHAT_TITLE:
        return session
    session["title"] = CANONICAL_BOT_CHAT_TITLE
    session["root_title"] = CANONICAL_BOT_CHAT_TITLE
    session["_lineage_root_id"] = lineage[0]
    session["_lineage_ids"] = list(lineage)
    return session
