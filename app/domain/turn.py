"""Channel-neutral turn policy passed by the caller."""

from dataclasses import dataclass

from app.domain.session import SessionSource


@dataclass(frozen=True, slots=True)
class TurnOptions:
    """Policies the caller chooses for one turn.

    ``budget_tokens`` is the channel cap. The service still clamps it against the
    configured model context, so callers do not duplicate that calculation.
    """

    budget_tokens: int
    generate_title: bool


@dataclass(frozen=True, slots=True)
class SessionBinding:
    """The channel identity to persist when the session is created."""

    source: SessionSource
    external_key: str | None = None
