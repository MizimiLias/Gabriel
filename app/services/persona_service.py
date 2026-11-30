"""Persona orchestration."""

from collections.abc import Sequence
from uuid import UUID

from app.exceptions.chat import PersonaNotFoundError
from app.repositories.persona_repository import (
    PersonaMessageDraft,
    PersonaMessageMutation,
    PersonaRecord,
    PersonaRepository,
    PersonaSummaryRow,
)


class PersonaService:
    """Coordinates persona validation and persistence."""

    def __init__(self, repository: PersonaRepository) -> None:
        self._repository = repository

    async def create(
        self,
        *,
        name: str,
        description: str | None,
        system_prompt: str,
        messages: Sequence[PersonaMessageDraft],
    ) -> PersonaRecord:
        """Create a persona."""

        return await self._repository.create(
            name=name,
            description=description,
            system_prompt=system_prompt,
            messages=messages,
        )

    async def list_all(self) -> list[PersonaSummaryRow]:
        """Return summaries for every persona."""

        return await self._repository.list_all()

    async def get(self, persona_id: UUID) -> PersonaRecord:
        """Return one persona or raise when it does not exist."""

        record = await self._repository.get(persona_id)
        if record is None:
            raise PersonaNotFoundError("The requested persona does not exist.")
        return record

    async def update(
        self,
        persona_id: UUID,
        *,
        name: str,
        description: str | None,
        system_prompt: str,
        messages: Sequence[PersonaMessageMutation],
    ) -> PersonaRecord:
        """Atomically update metadata and synchronize preset dialogue."""

        return await self._repository.update_with_messages(
            persona_id,
            name=name,
            description=description,
            system_prompt=system_prompt,
            messages=messages,
        )

    async def delete(self, persona_id: UUID) -> None:
        """Delete a persona and let the database clear references."""

        await self._repository.delete(persona_id)
