"""Unit tests for syntactic optimization CLI --dataset / --dataset-root and history_dir wiring."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ae.syntactic_optimization.cli import create_argument_parser, optimize_command
from ae.syntactic_optimization.use_case import OptimizeAgentResponse


@pytest.mark.unit
def test_syntactic_cli_parser_has_dataset_flags() -> None:
    parser = create_argument_parser()
    args = parser.parse_args(
        ["--dataset", "my_ds", "--dataset-root", "/tmp/custom_datasets", "--dry-run", "--no-mlflow"]
    )
    assert args.dataset == "my_ds"
    assert args.dataset_root == "/tmp/custom_datasets"
    assert args.dry_run is True
    assert args.no_mlflow is True


@pytest.mark.unit
def test_syntactic_cli_dataset_flag_wires_isolated_paths_and_history_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --dataset + --dataset-root resolve dataset-isolated ingestion/agents/history dirs."""
    import shutil

    repo_cfg = Path(__file__).resolve().parents[3] / "config"
    cfg_dir = tmp_path / "config"
    shutil.copytree(repo_cfg, cfg_dir)
    monkeypatch.chdir(tmp_path)

    ds_dir = tmp_path / "datasets" / "ds_alpha"
    (ds_dir / "ground_truth").mkdir(parents=True)
    (ds_dir / "sampling").mkdir(parents=True)
    (ds_dir / "ground_truth" / "ground_truth.csv").write_text(
        "pdf,record_id,value\ndoc_01.pdf,R1,10\n",
        encoding="utf-8",
    )
    (ds_dir / "sampling" / "splits.json").write_text(
        '{"train": ["doc_01"], "val": ["doc_01"], "test": []}',
        encoding="utf-8",
    )
    (ds_dir / "schema.yaml").write_text(
        "name: ds_alpha\n"
        "description: Test schema\n"
        "instruction_file: baseline_instruction.txt\n"
        "float_tolerance: 0.01\n"
        "compare_fields:\n"
        "  - record_id\n"
        "  - value\n"
        "fields:\n"
        "  record_id:\n"
        "    type: str\n"
        "  value:\n"
        "    type: str\n",
        encoding="utf-8",
    )
    (ds_dir / "baseline_instruction.txt").write_text("Extract fields.\n", encoding="utf-8")

    interim_ingest = tmp_path / "data" / "interim" / "ds_alpha" / "ingestion"
    interim_ingest.mkdir(parents=True)
    (interim_ingest / "doc_01.md").write_text("# Doc 01\n", encoding="utf-8")

    captured_requests = []
    captured_history_dirs = []

    fake_student = MagicMock()
    fake_student.model = "mock-student"

    def _fake_execute(self, req):
        captured_requests.append(req)
        return OptimizeAgentResponse(
            success=True,
            agent_path=None,
            final_metrics={"train_size": 1, "val_size": 1},
            trial_count=0,
            optimization_config={},
        )

    with (
        patch(
            "ae.syntactic_optimization.cli.setup_language_models",
            return_value=(fake_student, None),
        ),
        patch(
            "ae.syntactic_optimization.use_case.SyntacticOptimizationUseCase.execute",
            _fake_execute,
        ),
        patch(
            "ae.core.llm.history_logger.save_optimization_history",
            side_effect=lambda _s, _t, h_dir: captured_history_dirs.append(Path(h_dir)),
        ),
    ):
        rc = optimize_command(
            [
                "--config",
                str(cfg_dir),
                "--dataset",
                "ds_alpha",
                "--dataset-root",
                str(ds_dir),
                "--dry-run",
                "--no-mlflow",
            ]
        )

    assert rc == 0
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.gt_path.resolve() == (ds_dir / "ground_truth" / "ground_truth.csv").resolve()
    assert req.split_path.resolve() == (ds_dir / "sampling" / "splits.json").resolve()
    assert req.ingestion_dir.resolve() == interim_ingest.resolve()
    assert req.agents_dir is not None
    assert "ds_alpha" in str(req.agents_dir)
    assert req.history_dir is not None
    assert "research/experiments/_runtime" not in req.history_dir.as_posix()
    assert len(captured_history_dirs) == 1
    assert "research/experiments/_runtime" not in captured_history_dirs[0].as_posix()
