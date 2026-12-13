"""A tiny SQLAlchemy persistence layer for prediction history."""

from datetime import datetime, timezone
import json

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    model_version: Mapped[str] = mapped_column(String(40))
    inputs_json: Mapped[str] = mapped_column(Text)
    outputs_json: Mapped[str] = mapped_column(Text)


_engine = None
_Session = None


def initialize_database(database_url: str):
    global _engine, _Session
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    _engine = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)
    Base.metadata.create_all(_engine)
    _Session = sessionmaker(bind=_engine, expire_on_commit=False)


def save_prediction(model_version: str, inputs: dict, outputs: dict) -> int | None:
    if _Session is None:
        return None
    with _Session() as session:
        record = PredictionRecord(
            model_version=model_version,
            inputs_json=json.dumps(inputs),
            outputs_json=json.dumps(outputs),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return record.id


def recent_predictions(limit: int = 25) -> list[dict]:
    if _Session is None:
        return []
    with _Session() as session:
        statement = select(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit)
        rows = session.scalars(statement).all()
        return [
            {
                "id": row.id,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "model_version": row.model_version,
                "inputs": json.loads(row.inputs_json),
                "outputs": json.loads(row.outputs_json),
            }
            for row in rows
        ]
