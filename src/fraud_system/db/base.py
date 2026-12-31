"""Declarative base and custom cross-dialect column types."""

from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import BigInteger, DateTime
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


class UTCDateTime(TypeDecorator[datetime]):
    """Stores timezone-aware UTC datetimes safely across SQLite and PostgreSQL."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class MoneyCents(TypeDecorator[Decimal]):
    """Stores monetary values losslessly as integer cents for exact arithmetic and SQL sorting.

    Avoids floating-point rounding drift and SQLite Decimal warnings while keeping
    numeric comparisons (>, <, BETWEEN, ORDER BY) accurate in SQL queries.
    """

    impl = BigInteger
    cache_ok = True
    _QUANT = Decimal("0.01")

    def process_bind_param(self, value: Any, dialect: Dialect) -> int | None:
        if value is None:
            return None
        decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
        quantized = decimal_value.quantize(self._QUANT, rounding=ROUND_HALF_UP)
        return int(quantized * 100)

    def process_result_value(self, value: int | None, dialect: Dialect) -> Decimal | None:
        if value is None:
            return None
        return (Decimal(value) / Decimal(100)).quantize(self._QUANT)
