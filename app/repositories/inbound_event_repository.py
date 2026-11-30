"""Persistence operations for integration event idempotency claims."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.session import SessionSource
from app.entities.inbound_event import InboundEvent

# A processing claim older than this is assumed abandoned after a crash or hang.
_PROCESSING_LEASE = timedelta(minutes=10)


class InboundEventRepository:
    """Database gateway for external event idempotency claims."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def claim(self, source: SessionSource, external_event_id: str) -> bool:
        """Claim an event, returning false when it was already received."""

        now = datetime.now(UTC)
        statement = (
            postgresql_insert(InboundEvent)
            .values(
                source=source.value,
                external_event_id=external_event_id,
                status="processing",
                received_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(
                index_elements=[InboundEvent.source, InboundEvent.external_event_id]
            )
            .returning(InboundEvent.external_event_id)
        )
        try:
            claimed = await self._session.scalar(statement)
            if claimed is None:
                reclaim = (
                    update(InboundEvent)
                    .where(
                        InboundEvent.source == source.value,
                        InboundEvent.external_event_id == external_event_id,
                        InboundEvent.status == "processing",
                        InboundEvent.updated_at < now - _PROCESSING_LEASE,
                    )
                    .values(updated_at=now)
                    .returning(InboundEvent.external_event_id)
                )
                claimed = await self._session.scalar(reclaim)
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise
        return claimed is not None

    async def mark_completed(self, source: SessionSource, external_event_id: str) -> None:
        """Record successful processing of a claimed event."""

        await self._update_status(source, external_event_id, status="completed")

    async def mark_failed(
        self, source: SessionSource, external_event_id: str, error_type: str
    ) -> None:
        """Record failed processing without allowing an automatic duplicate retry."""

        await self._update_status(
            source,
            external_event_id,
            status="failed",
            error_type=error_type,
        )

    async def _update_status(
        self,
        source: SessionSource,
        external_event_id: str,
        *,
        status: str,
        error_type: str | None = None,
    ) -> None:
        now = datetime.now(UTC)
        statement = (
            update(InboundEvent)
            .where(
                InboundEvent.source == source.value,
                InboundEvent.external_event_id == external_event_id,
            )
            .values(status=status, processed_at=now, updated_at=now, error_type=error_type)
        )
        try:
            await self._session.execute(statement)
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise
