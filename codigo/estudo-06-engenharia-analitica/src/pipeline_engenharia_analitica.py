"""Pipeline demonstrativo Bronze/Silver/Gold com dados inteiramente sintéticos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = 10_000
DQ_MIN_ACCEPTED_RATE = 0.995
FRESHNESS_SLA_SECONDS = 900
OUTPUT_MARKER = ".pipeline-study-output"
BRONZE_COLUMNS = (
    "source_record_id",
    "event_id",
    "event_date",
    "event_ts",
    "ingested_at",
    "amount_cents",
    "status",
    "product",
)


def generate_synthetic_events(rows: int = DEFAULT_ROWS) -> list[dict[str, Any]]:
    """Gera eventos determinísticos sem representar pessoas ou operações reais."""
    if rows < 1:
        raise ValueError("rows deve ser maior que zero.")

    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    products = ("card", "transfer", "invoice")
    statuses = ("settled", "declined", "pending")
    events: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []

    for index in range(rows):
        event_time = start + timedelta(
            days=index % 30,
            minutes=(index * 29) % 1_440,
        )
        event = {
            "source_record_id": f"src-{index:08d}",
            "event_id": f"SYN-{index:08d}",
            "event_date": event_time.date().isoformat(),
            "event_ts": event_time.isoformat(timespec="seconds"),
            "ingested_at": (event_time + timedelta(seconds=(index * 37) % 900)).isoformat(
                timespec="seconds"
            ),
            "amount_cents": 2_500 + (index * 7_919) % 250_000,
            "status": statuses[index % len(statuses)],
            "product": products[(index + index // 30) % len(products)],
        }

        if index > 0 and index % 997 == 0:
            event["event_date"] = ""
        elif index > 0 and index % 991 == 0:
            event["amount_cents"] = -event["amount_cents"]
        elif index > 0 and index % 1_009 == 0:
            event["status"] = "unknown"

        events.append(event)
        if index > 0 and index % 101 == 0:
            duplicate = event.copy()
            duplicate["source_record_id"] = f"retry-{index:08d}"
            duplicate_rows.append(duplicate)

    return events + duplicate_rows


def generate_quality_incident_events(
    rows: int = DEFAULT_ROWS, corrupted_events: int = 22
) -> list[dict[str, Any]]:
    """Gera o lote padrão com falha sintética de qualidade reproduzível."""
    if corrupted_events < 1 or corrupted_events > rows:
        raise ValueError("corrupted_events deve estar entre 1 e rows.")

    events = generate_synthetic_events(rows)
    for event in events[:corrupted_events]:
        event["amount_cents"] = -1
    return events


def _create_bronze_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE bronze_events (
            source_record_id TEXT NOT NULL PRIMARY KEY,
            event_id TEXT,
            event_date TEXT,
            event_ts TEXT,
            ingested_at TEXT,
            amount_cents INTEGER,
            status TEXT,
            product TEXT
        )
        """
    )


def _load_bronze(
    connection: sqlite3.Connection, events: list[dict[str, Any]]
) -> int:
    before = connection.total_changes
    placeholders = ", ".join("?" for _ in BRONZE_COLUMNS)
    columns = ", ".join(BRONZE_COLUMNS)
    connection.executemany(
        f"INSERT OR IGNORE INTO bronze_events ({columns}) VALUES ({placeholders})",
        [tuple(event.get(column) for column in BRONZE_COLUMNS) for event in events],
    )
    return connection.total_changes - before


def _run_sql(connection: sqlite3.Connection, name: str) -> None:
    sql_path = STUDY_ROOT / "sql" / name
    connection.executescript(sql_path.read_text(encoding="utf-8"))


def _count(connection: sqlite3.Connection, query: str) -> int:
    return int(connection.execute(query).fetchone()[0])


def _percentile_nearest_rank(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _ingestion_lags(connection: sqlite3.Connection) -> list[int]:
    rows = connection.execute(
        "SELECT event_ts, ingested_at FROM silver_events ORDER BY event_id"
    ).fetchall()
    lags: list[int] = []
    for event_ts, ingested_at in rows:
        event_time = datetime.fromisoformat(event_ts)
        ingested_time = datetime.fromisoformat(ingested_at)
        lags.append(int((ingested_time - event_time).total_seconds()))
    return lags


def _build_summary(
    connection: sqlite3.Connection,
    source_record_count: int,
    first_load_rows: int,
    replay_inserted_rows: int,
) -> dict[str, int | float | str]:
    unique_events = _count(
        connection, "SELECT COUNT(DISTINCT event_id) FROM bronze_events"
    )
    accepted = _count(connection, "SELECT COUNT(*) FROM silver_events")
    quarantined = _count(connection, "SELECT COUNT(*) FROM silver_quarantine")
    duplicate_events = _count(
        connection,
        "SELECT COUNT(*) FROM silver_quarantine "
        "WHERE rejection_reason = 'duplicate_business_key'",
    )
    invalid_events = quarantined - duplicate_events
    acceptance_rate = accepted / unique_events if unique_events else 0.0
    lags = _ingestion_lags(connection)
    p95_lag = _percentile_nearest_rank(lags, 0.95)
    gold_candidate_rows = _count(connection, "SELECT COUNT(*) FROM gold_daily")
    candidate_partitions = _count(
        connection, "SELECT COUNT(DISTINCT event_date) FROM gold_daily"
    )
    dq_pass = acceptance_rate >= DQ_MIN_ACCEPTED_RATE
    freshness_pass = p95_lag <= FRESHNESS_SLA_SECONDS
    publish_gold = dq_pass and freshness_pass

    return {
        "synthetic_events": unique_events,
        "source_records": source_record_count,
        "bronze_rows_after_retry": _count(
            connection, "SELECT COUNT(*) FROM bronze_events"
        ),
        "bronze_rows_inserted_first_load": first_load_rows,
        "bronze_rows_inserted_on_retry": replay_inserted_rows,
        "append_only_rows_after_retry": source_record_count * 2,
        "silver_accepted": accepted,
        "silver_quarantined": quarantined,
        "duplicate_business_keys_quarantined": duplicate_events,
        "invalid_events_quarantined": invalid_events,
        "accepted_rate": round(acceptance_rate, 4),
        "accepted_rate_threshold": DQ_MIN_ACCEPTED_RATE,
        "data_quality_gate": "PASS" if dq_pass else "FAIL",
        "gold_candidate_rows": gold_candidate_rows,
        "gold_rows": gold_candidate_rows if publish_gold else 0,
        "partition_key": "event_date",
        "gold_partitions": candidate_partitions if publish_gold else 0,
        "gold_publication": "PUBLISHED" if publish_gold else "BLOCKED",
        "ingestion_lag_p95_seconds": p95_lag,
        "freshness_sla_seconds": FRESHNESS_SLA_SECONDS,
        "freshness_sla": "PASS" if freshness_pass else "FAIL",
        "pipeline_status": "PASS" if publish_gold else "FAIL",
    }


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[tuple[Any, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _prepare_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / OUTPUT_MARKER
    if any(output_dir.iterdir()) and (
        not marker.is_file()
        or marker.read_text(encoding="utf-8") != "synthetic-pipeline-output-v1\n"
    ):
        raise FileExistsError(
            f"A pasta de saída não está vazia nem pertence ao pipeline: {output_dir}"
        )

    for name in ("bronze", "silver", "gold", "observability"):
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    marker.write_text("synthetic-pipeline-output-v1\n", encoding="utf-8")


def _export_layers(
    connection: sqlite3.Connection, output_dir: Path, publish_gold: bool
) -> None:
    bronze_rows = connection.execute(
        f"SELECT {', '.join(BRONZE_COLUMNS)} FROM bronze_events "
        "ORDER BY source_record_id"
    ).fetchall()
    _write_csv(output_dir / "bronze" / "events.csv", BRONZE_COLUMNS, bronze_rows)

    silver_columns = (
        "source_record_id",
        "event_id",
        "event_date",
        "event_ts",
        "ingested_at",
        "amount_cents",
        "status",
        "product",
    )
    silver_rows = connection.execute(
        f"SELECT {', '.join(silver_columns)} FROM silver_events ORDER BY event_id"
    ).fetchall()
    _write_csv(output_dir / "silver" / "events.csv", silver_columns, silver_rows)

    rejection_columns = ("source_record_id", "event_id", "rejection_reason")
    rejections = connection.execute(
        "SELECT source_record_id, event_id, rejection_reason "
        "FROM silver_quarantine ORDER BY source_record_id"
    ).fetchall()
    _write_csv(
        output_dir / "silver" / "quarantine.csv", rejection_columns, rejections
    )

    if not publish_gold:
        return

    gold_columns = (
        "event_date",
        "product",
        "event_count",
        "settled_count",
        "settled_amount_cents",
    )
    gold_rows = connection.execute(
        f"SELECT {', '.join(gold_columns)} FROM gold_daily "
        "ORDER BY event_date, product"
    ).fetchall()
    by_date: dict[str, list[tuple[Any, ...]]] = {}
    for row in gold_rows:
        by_date.setdefault(str(row[0]), []).append(row)
    for event_date, rows in by_date.items():
        _write_csv(
            output_dir / "gold" / f"event_date={event_date}" / "part-00000.csv",
            gold_columns,
            rows,
        )


def run_pipeline(
    output_dir: Path,
    rows: int = DEFAULT_ROWS,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, int | float | str]:
    """Executa a ingestão idempotente, os contratos Silver e a agregação Gold."""
    records = events if events is not None else generate_synthetic_events(rows)
    if not records:
        raise ValueError("O lote não pode estar vazio.")

    _prepare_output(output_dir)
    with sqlite3.connect(":memory:") as connection:
        _create_bronze_table(connection)
        first_load = _load_bronze(connection, records)
        replay_inserted = _load_bronze(connection, records)
        _run_sql(connection, "silver.sql")
        _run_sql(connection, "gold.sql")
        summary = _build_summary(
            connection, len(records), first_load, replay_inserted
        )
        _export_layers(
            connection,
            output_dir,
            publish_gold=summary["pipeline_status"] == "PASS",
        )

    observability_dir = output_dir / "observability"
    observability_dir.mkdir(parents=True, exist_ok=True)
    (observability_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa o pipeline Bronze/Silver/Gold com eventos sintéticos."
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument(
        "--scenario",
        choices=("baseline", "quality-incident"),
        default="baseline",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    events = (
        generate_quality_incident_events(args.rows)
        if args.scenario == "quality-incident"
        else None
    )
    summary = run_pipeline(args.output_dir, rows=args.rows, events=events)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
