"""Testes do pipeline sintético de Engenharia Analítica em Escala."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = STUDY_ROOT / "src" / "pipeline_engenharia_analitica.py"
SPEC = importlib.util.spec_from_file_location("pipeline_engenharia_analitica", PIPELINE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Não foi possível carregar o pipeline do estudo.")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class AnalyticsPipelineTests(unittest.TestCase):
    def test_seeded_pipeline_satisfies_contracts_and_slas(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "run"
            summary = pipeline.run_pipeline(output)
            expected_results = json.loads(
                (STUDY_ROOT / "resultados" / "resumo_execucao.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(summary, expected_results)
            self.assertEqual(summary["synthetic_events"], 10_000)
            self.assertEqual(summary["source_records"], 10_099)
            self.assertEqual(summary["bronze_rows_after_retry"], 10_099)
            self.assertEqual(summary["bronze_rows_inserted_on_retry"], 0)
            self.assertEqual(summary["silver_accepted"], 9_971)
            self.assertEqual(summary["silver_quarantined"], 128)
            self.assertEqual(summary["duplicate_business_keys_quarantined"], 99)
            self.assertEqual(summary["invalid_events_quarantined"], 29)
            self.assertEqual(summary["accepted_rate"], 0.9971)
            self.assertEqual(summary["data_quality_gate"], "PASS")
            self.assertEqual(summary["gold_candidate_rows"], 90)
            self.assertEqual(summary["gold_rows"], 90)
            self.assertEqual(summary["gold_partitions"], 30)
            self.assertEqual(summary["gold_publication"], "PUBLISHED")
            self.assertLessEqual(
                summary["ingestion_lag_p95_seconds"],
                summary["freshness_sla_seconds"],
            )
            self.assertEqual(summary["pipeline_status"], "PASS")

    def test_quality_incident_fails_gate_and_blocks_gold_publication(self):
        events = pipeline.generate_quality_incident_events()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "quality-incident"
            summary = pipeline.run_pipeline(output, events=events)

        self.assertEqual(summary["synthetic_events"], 10_000)
        self.assertEqual(summary["source_records"], 10_099)
        self.assertEqual(summary["silver_accepted"], 9_949)
        self.assertEqual(summary["silver_quarantined"], 150)
        self.assertEqual(summary["duplicate_business_keys_quarantined"], 99)
        self.assertEqual(summary["invalid_events_quarantined"], 51)
        self.assertEqual(summary["accepted_rate"], 0.9949)
        self.assertEqual(summary["data_quality_gate"], "FAIL")
        self.assertEqual(summary["ingestion_lag_p95_seconds"], 854)
        self.assertEqual(summary["freshness_sla"], "PASS")
        self.assertEqual(summary["gold_candidate_rows"], 90)
        self.assertEqual(summary["gold_rows"], 0)
        self.assertEqual(summary["gold_partitions"], 0)
        self.assertEqual(summary["gold_publication"], "BLOCKED")
        self.assertEqual(summary["pipeline_status"], "FAIL")
        self.assertEqual(summary["silver_accepted"] + summary["silver_quarantined"], 10_099)
        self.assertFalse((output / "gold").exists())

    def test_quality_and_freshness_failures_are_reported_as_blocking(self):
        invalid_event = pipeline.generate_synthetic_events(1)[0]
        invalid_event["amount_cents"] = -1
        null_status_event = pipeline.generate_synthetic_events(1)[0]
        null_status_event["source_record_id"] = "src-null-status"
        null_status_event["event_id"] = "SYN-NULL-STATUS"
        null_status_event["status"] = None
        late_event = pipeline.generate_synthetic_events(1)[0]
        late_event["source_record_id"] = "src-late"
        late_event["event_id"] = "SYN-LATE"
        event_time = datetime.fromisoformat(late_event["event_ts"])
        late_event["event_ts"] = (event_time + timedelta(days=1)).isoformat(
            timespec="seconds"
        )
        late_event["ingested_at"] = (
            datetime.fromisoformat(late_event["event_ts"]) + timedelta(seconds=901)
        ).isoformat(timespec="seconds")
        late_event["event_date"] = datetime.fromisoformat(
            late_event["event_ts"]
        ).date().isoformat()

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "run"
            summary = pipeline.run_pipeline(
                output, events=[invalid_event, null_status_event, late_event]
            )

        self.assertEqual(summary["data_quality_gate"], "FAIL")
        self.assertEqual(summary["freshness_sla"], "FAIL")
        self.assertEqual(summary["pipeline_status"], "FAIL")
        self.assertEqual(summary["invalid_events_quarantined"], 2)
        self.assertFalse((output / "gold").exists())

    def test_retry_rebuild_is_deterministic_and_writes_date_partitions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "run"
            pipeline.run_pipeline(output)
            summary_path = output / "observability" / "run_summary.json"
            first_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            first_gold = sorted((output / "gold").glob("event_date=*/part-*.csv"))
            self.assertEqual(len(first_gold), 30)
            self.assertEqual(
                len({path.parent.name for path in first_gold}),
                30,
            )

            summary = pipeline.run_pipeline(output)
            second_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()

            self.assertEqual(first_hash, second_hash)
            self.assertEqual(summary["bronze_rows_inserted_on_retry"], 0)
            self.assertEqual(
                len(sorted((output / "gold").glob("event_date=*/part-*.csv"))),
                30,
            )

    def test_output_does_not_overwrite_an_unowned_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "existing"
            output.mkdir()
            important_file = output / "keep.txt"
            important_file.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                pipeline.run_pipeline(output, rows=100)

            self.assertEqual(important_file.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
