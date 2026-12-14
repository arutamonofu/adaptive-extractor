"""Unit tests for ae.core.storage.migrations (AgentMigrator & GroundTruthMigrator)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ae.core.exceptions import InvalidDataFormatError
from ae.core.schema.config import FieldSpec, RowConverterConfig, SchemaConfig
from ae.core.storage.migrations import (
    AgentMigrator,
    GroundTruthMigrator,
    migrate_all_agents,
    migrate_all_ground_truth,
)


@pytest.mark.unit
class TestAgentMigrator:
    def test_detect_version_and_needs_migration_handles_missing_and_corrupt(self, tmp_path: Path):
        migrator = AgentMigrator()

        missing = tmp_path / "does_not_exist.json"
        assert migrator.needs_migration(missing) is False

        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{not valid json", encoding="utf-8")
        assert migrator.needs_migration(corrupt) is False

        non_dict = tmp_path / "list.json"
        non_dict.write_text("[1, 2, 3]", encoding="utf-8")
        assert migrator.needs_migration(non_dict) is False

        current_dspy = tmp_path / "agent_current.json"
        current_dspy.write_text(json.dumps({"dspy": {"prog": {}}}), encoding="utf-8")
        assert migrator.needs_migration(current_dspy) is False

        legacy = tmp_path / "agent_legacy.json"
        legacy.write_text(json.dumps({"version": "0.9", "payload": 1}), encoding="utf-8")
        assert migrator.needs_migration(legacy) is True

    def test_migrate_creates_backup_and_migrates_data(self, tmp_path: Path):
        migrator = AgentMigrator()
        migrator._migrations["0.9"] = lambda d: {**d, "version": "1.0", "migrated": True}

        agent_path = tmp_path / "agent_v09.json"
        agent_path.write_text(json.dumps({"version": "0.9", "foo": "bar"}), encoding="utf-8")

        migrator.migrate(agent_path, backup=True)
        bak_path = tmp_path / "agent_v09.json.bak"
        assert bak_path.exists()
        assert json.loads(bak_path.read_text(encoding="utf-8"))["version"] == "0.9"
        migrated = json.loads(agent_path.read_text(encoding="utf-8"))
        assert migrated["version"] == "1.0"
        assert migrated["migrated"] is True

        bad_path = tmp_path / "bad.json"
        bad_path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(InvalidDataFormatError):
            migrator.migrate(bad_path)

    def test_migrate_all_agents_skips_meta_json_and_handles_corrupt(self, tmp_path: Path):
        agent_path = tmp_path / "agent_20260101_000000.json"
        meta_path = tmp_path / "agent_20260101_000000.meta.json"
        corrupt_path = tmp_path / "agent_broken.json"

        agent_path.write_text(json.dumps({"dspy": {"step": 1}}), encoding="utf-8")
        meta_content = {"created_at": "2026-01-01T00:00:00", "model_version": "test"}
        meta_path.write_text(json.dumps(meta_content), encoding="utf-8")
        corrupt_path.write_text("{broken", encoding="utf-8")

        reports = migrate_all_agents(tmp_path, dry_run=False)
        reported_paths = {Path(r["path"]).name: r for r in reports}

        assert "agent_20260101_000000.meta.json" not in reported_paths
        assert not (tmp_path / "agent_20260101_000000.meta.json.bak").exists()
        assert json.loads(meta_path.read_text(encoding="utf-8")) == meta_content

        assert reported_paths["agent_20260101_000000.json"]["action"] == "skip"
        assert reported_paths["agent_20260101_000000.json"]["status"] == "up_to_date"
        assert reported_paths["agent_broken.json"]["status"] == "error"


@pytest.mark.unit
class TestGroundTruthMigrator:
    @staticmethod
    def _sample_schema() -> SchemaConfig:
        return SchemaConfig(
            name="test_chem",
            fields={
                "compound_id": FieldSpec(type=str, description="Compound"),
                "mic_value": FieldSpec(type=str, description="MIC"),
                "mic_unit": FieldSpec(type=str, description="Unit", required=False),
            },
            compare_fields=["compound_id", "mic_value"],
            row_converter=RowConverterConfig(
                mapping={"mic_value": ["mic", "mic_ug_ml"]}
            ),
        )

    def test_valid_gt_with_pdf_or_doi_id_and_row_converter_is_not_destroyed(self, tmp_path: Path):
        schema = self._sample_schema()
        gt_csv = tmp_path / "gt.csv"
        pd.DataFrame(
            [
                {
                    "pdf": "paper1.pdf",
                    "compound_id": "C1",
                    "mic": "12.5",
                    "mic_unit": "ug/mL",
                    "curator_note": "verified",
                }
            ]
        ).to_csv(gt_csv, index=False)

        migrator = GroundTruthMigrator(schema_config=schema)
        assert migrator.detect_format(gt_csv) == "schema"
        assert migrator.needs_migration(gt_csv) is False

        reports = migrate_all_ground_truth(tmp_path, dry_run=False, migrator=migrator)
        assert len(reports) == 1
        assert reports[0]["action"] == "skip"
        assert reports[0]["status"] == "up_to_date"

        df_after = pd.read_csv(gt_csv)
        assert list(df_after.columns) == ["pdf", "compound_id", "mic", "mic_unit", "curator_note"]
        assert df_after.loc[0, "pdf"] == "paper1.pdf"
        assert df_after.loc[0, "mic"] == 12.5
        assert df_after.loc[0, "curator_note"] == "verified"

    def test_partial_gt_adds_missing_columns_and_preserves_doi_and_aux_columns(
        self, tmp_path: Path
    ):
        schema = self._sample_schema()
        gt_csv = tmp_path / "partial_gt.csv"
        pd.DataFrame(
            [
                {
                    "doi": "10.1000/xyz",
                    "compound_id": "C2",
                    "mic_ug_ml": "4.0",
                    "extra_col": "keep_me",
                }
            ]
        ).to_csv(gt_csv, index=False)

        migrator = GroundTruthMigrator(schema_config=schema)
        assert migrator.detect_format(gt_csv) == "schema"
        assert migrator.needs_migration(gt_csv) is True

        migrator.migrate(gt_csv)
        assert (tmp_path / "partial_gt.csv.bak").exists()

        df_after = pd.read_csv(gt_csv)
        assert "doi" in df_after.columns
        assert "filename" not in df_after.columns
        assert "mic_ug_ml" in df_after.columns
        assert "mic_value" not in df_after.columns
        assert "mic_unit" in df_after.columns
        assert "extra_col" in df_after.columns
        assert df_after.loc[0, "doi"] == "10.1000/xyz"
        assert df_after.loc[0, "extra_col"] == "keep_me"
