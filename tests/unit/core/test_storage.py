import json

import pytest

from ae.core.storage import (
    AgentMetadata,
    AgentRepository,
    GroundTruthRepository,
    create_random_split,
    load_agent,
    load_ground_truth,
    load_split,
    save_agent,
    save_splits,
)


@pytest.mark.unit
class TestStorage:
    """Consolidated unit tests for storage repositories and functional API."""

    def test_agent_storage(self, tmp_path, sample_agent_dict, sample_agent_metadata):
        """Test functional and class-based agent saving, loading, listing, and deletion."""
        agents_dir = tmp_path / "agents"
        agents_dir.mkdir()

        # Remove task_name from sample_agent_metadata dict if present
        if "task_name" in sample_agent_metadata:
            sample_agent_metadata.pop("task_name")

        # Functional save
        metadata = AgentMetadata(**sample_agent_metadata)
        agent_path = save_agent(sample_agent_dict, agents_dir, metadata=metadata)

        # Functional load
        loaded_agent, loaded_meta = load_agent(agent_path)
        assert loaded_agent["lm"]["model"] == "test-model"

        # Repository-based list and delete
        repo = AgentRepository(agents_dir=agents_dir)
        agents = repo.list_agents()
        assert len(agents) == 1
        assert agents[0] == agent_path

        repo.delete(agent_path)
        assert len(repo.list_agents()) == 0

    def test_ground_truth_storage(self, tmp_path, sample_gt_csv, row_converter):
        """Test loading ground truth and document key normalization."""
        # Functional load
        gt_data = load_ground_truth(sample_gt_csv, row_converter)
        assert "paper1" in gt_data
        assert gt_data["paper1"][0].formula == "Fe3O4"

        # Repository load
        repo = GroundTruthRepository()
        assert repo._normalize_document_key("paper1.pdf") == "paper1"
        assert repo._normalize_document_key("paper2.PDF") == "paper2"

    def test_data_splits(self, tmp_path, sample_splits_json):
        """Test loading, saving, creating, and validating train/val/test data splits."""
        # Load functional
        splits = load_split(sample_splits_json, "train")
        assert splits == {"paper1", "paper2"}

        # Save and create random split
        out_splits_file = tmp_path / "new_splits.json"
        all_ids = ["paper1", "paper2", "paper3", "paper4", "paper5"]

        splits_dict = create_random_split(all_ids, train_ratio=0.6)
        save_splits(splits_dict, out_splits_file)

        assert out_splits_file.exists()
        loaded = json.loads(out_splits_file.read_text())
        assert len(loaded["train"]) == 3
        assert len(loaded["test"]) == 2

    def test_backward_compatibility(self, tmp_path):
        """Verify class-based repository wrappers delegate to the functional API."""
        repo = AgentRepository(agents_dir=tmp_path)
        assert repo.agents_dir == tmp_path

    def test_load_split_ordered_preserves_json_order_and_deduplicates(self, tmp_path):
        (
            "load_split_ordered preserves non-alphabetical JSON order, deduplicates, and handles "
            "missing splits."
        )
        from ae.core.storage.splits import load_split_ordered

        splits_file = tmp_path / "splits.json"
        splits_file.write_text(
            json.dumps(
                {
                    "train": ["zeta.pdf", "alpha.pdf", "zeta.PDF", "beta.pdf"],
                    "val": ["omega", "delta"],
                }
            ),
            encoding="utf-8",
        )

        assert load_split_ordered(splits_file, "train") == ["zeta", "alpha", "beta"]
        assert load_split_ordered(splits_file, "train", normalize_keys=False) == [
            "zeta.pdf",
            "alpha.pdf",
            "zeta.PDF",
            "beta.pdf",
        ]
        assert load_split_ordered(splits_file, "val") == ["omega", "delta"]
        assert load_split_ordered(splits_file, "missing_split") == []

    def test_migrations_preserve_meta_json_and_valid_gt_columns(self, tmp_path):
        (
            "BUG-017: migrate_all_agents ignores *.meta.json and GroundTruthMigrator preserves "
            "ID/alias/extra cols."
        )
        import pandas as pd

        from ae.core.schema.config import FieldSpec, RowConverterConfig, SchemaConfig
        from ae.core.storage.migrations import (
            GroundTruthMigrator,
            migrate_all_agents,
            migrate_all_ground_truth,
        )

        agents_dir = tmp_path / "agents"
        agents_dir.mkdir()
        (agents_dir / "agent_1.json").write_text(json.dumps({"dspy": {}}), encoding="utf-8")
        meta_path = agents_dir / "agent_1.meta.json"
        meta_path.write_text(json.dumps({"model_version": "v1"}), encoding="utf-8")

        agent_reports = migrate_all_agents(agents_dir, dry_run=False)
        assert not (agents_dir / "agent_1.meta.json.bak").exists()
        assert all(not r["path"].endswith(".meta.json") for r in agent_reports)

        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        gt_csv = gt_dir / "gt.csv"
        pd.DataFrame(
            [{"pdf": "doc1.pdf", "compound_id": "A", "mic": "5", "notes": "keep"}]
        ).to_csv(gt_csv, index=False)

        schema = SchemaConfig(
            name="s",
            fields={
                "compound_id": FieldSpec(type=str, description="ID"),
                "mic_value": FieldSpec(type=str, description="MIC"),
            },
            compare_fields=["compound_id"],
            row_converter=RowConverterConfig(mapping={"mic_value": ["mic"]}),
        )
        migrator = GroundTruthMigrator(schema_config=schema)
        gt_reports = migrate_all_ground_truth(gt_dir, dry_run=False, migrator=migrator)
        assert gt_reports[0]["action"] == "skip"
        df_after = pd.read_csv(gt_csv)
        assert set(["pdf", "compound_id", "mic", "notes"]).issubset(df_after.columns)

