"""Profile-selected database client and application-owned lifecycle."""

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional, cast

from ragtime.config import settings
from ragtime.core.logging import get_logger
from ragtime.core.performance import track_operation
from ragtime.core.profiles import desktop_database_url, desktop_launch
from ragtime.desktop_db_types import Prisma

logger = get_logger(__name__)


if TYPE_CHECKING or desktop_launch() is None:
    from prisma._types import PrismaMethod
    from pydantic import BaseModel

    class InstrumentedPrisma(Prisma):
        """Generated server client with payload-free operation timings."""

        async def _execute(
            self,
            *,
            method: PrismaMethod,
            arguments: dict[str, Any],
            model: type[BaseModel] | None = None,
            root_selection: list[str] | None = None,
        ) -> Any:
            model_name = model.__name__ if model is not None else "raw"
            with track_operation(f"db.{model_name}.{method}"):
                parent = cast(Any, super())
                return await parent._execute(
                    method=method,
                    arguments=arguments,
                    model=model,
                    root_selection=root_selection,
                )

    def _new_client() -> Prisma:
        return InstrumentedPrisma(http={"timeout": settings.prisma_timeout})

else:

    class InstrumentedPrisma(Prisma):
        """The desktop client records each typed and raw operation itself."""

        def __init__(self) -> None:
            super().__init__(desktop_database_url())

    def _new_client() -> Prisma:
        return InstrumentedPrisma()


class DatabaseManager:
    """Manages the application database connection."""

    def __init__(self) -> None:
        self._db: Optional[Prisma] = None

    @property
    def client(self) -> Prisma:
        """Get the application client instance.

        Raises:
            RuntimeError: If the database is not connected.
        """
        if self._db is None or not self._db.is_connected():
            raise RuntimeError("Database is not connected. Call connect() first.")
        return self._db

    def is_connected(self) -> bool:
        """Check if database is connected."""
        return self._db is not None and self._db.is_connected()

    async def connect(self) -> Prisma:
        """Connect to the database and return the application client."""
        if self._db is None:
            self._db = _new_client()

        if not self._db.is_connected():
            logger.info("Connecting to database...")
            await self._db.connect()
            logger.info("Database connected successfully")

        return self._db

    async def disconnect(self) -> None:
        """Disconnect from the database."""
        if self._db is not None and self._db.is_connected():
            logger.info("Disconnecting from database...")
            await self._db.disconnect()
            logger.info("Database disconnected")


# Global database manager instance
_manager = DatabaseManager()


async def get_db() -> Prisma:
    """Get the global Prisma client instance."""
    return _manager.client


async def connect_db() -> Prisma:
    """Connect to the database and return the Prisma client."""
    return await _manager.connect()


async def disconnect_db() -> None:
    """Disconnect from the database."""
    await _manager.disconnect()


@asynccontextmanager
async def db_lifespan() -> AsyncGenerator[Prisma, None]:
    """Context manager for database lifecycle.

    Usage:
        async with db_lifespan() as db:
            # use db
    """
    db = await connect_db()
    try:
        yield db
    finally:
        await disconnect_db()
