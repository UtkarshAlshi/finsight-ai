"""Create document_chunks table with tsvector BM25 index.

Idempotent (IF NOT EXISTS) so it can be applied to databases that were already
created by the old ``seed_qdrant.py --reset`` path.

Revision ID: 0001
Revises:
Create Date: 2026-12-21
"""

from collections.abc import Sequence

from alembic import op

from finsight.db import SCHEMA_STATEMENTS

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for stmt in SCHEMA_STATEMENTS:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS document_chunks")
