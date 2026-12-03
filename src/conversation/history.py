"""
Conversation history — in-memory session manager.

Design rationale
----------------
RAG pipelines are stateless by nature: each retrieval call is
independent.  History is injected into the LLM prompt so the model
can resolve pronouns ("what causes *it*?") and follow-up questions
("what about prevention?") without re-asking for context.

We deliberately keep this simple:
- Plain Python list; no external DB.
- Capped at MAX_TURNS to prevent the prompt from growing unbounded.
- Each entry is a plain dict: {"role": "user"|"assistant", "content": str}

For multi-user deployments (e.g. a web app), instantiate one
ConversationHistory per user session.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone


MAX_TURNS = 20       # pairs stored; older turns are dropped


@dataclass
class Turn:
    role:      str          # "user" or "assistant"
    content:   str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    refused:   bool = False


class ConversationHistory:
    """
    Manages a single conversation session.

    Usage
    -----
    history = ConversationHistory()
    history.add_user("ما أعراض السكري؟")
    answer = pipeline.answer(history.last_question, history.to_llm_format())
    history.add_assistant(answer.text, refused=answer.refused)
    """

    def __init__(self, max_turns: int = MAX_TURNS) -> None:
        self._turns:    list[Turn] = []
        self._max_turns = max_turns

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_user(self, text: str) -> None:
        self._turns.append(Turn(role="user", content=text))
        self._trim()

    def add_assistant(self, text: str, refused: bool = False) -> None:
        self._turns.append(
            Turn(role="assistant", content=text, refused=refused)
        )
        self._trim()

    def clear(self) -> None:
        self._turns.clear()

    # ------------------------------------------------------------------
    # Read access
    # ------------------------------------------------------------------

    @property
    def last_question(self) -> str:
        """Return the most recent user message, or empty string."""
        for turn in reversed(self._turns):
            if turn.role == "user":
                return turn.content
        return ""

    def to_llm_format(self) -> list[dict]:
        """
        Return history as a list of {"role": ..., "content": ...} dicts
        suitable for passing to pipeline.answer().
        """
        return [
            {"role": t.role, "content": t.content}
            for t in self._turns
        ]

    def to_display_format(self) -> list[dict]:
        """
        Return history with timestamps and refusal flags, suitable for
        rendering in a UI.
        """
        return [
            {
                "role":      t.role,
                "content":   t.content,
                "timestamp": t.timestamp,
                "refused":   t.refused,
            }
            for t in self._turns
        ]

    def __len__(self) -> int:
        return len(self._turns)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _trim(self) -> None:
        """Keep only the most recent MAX_TURNS turns."""
        if len(self._turns) > self._max_turns:
            self._turns = self._turns[-self._max_turns:]
