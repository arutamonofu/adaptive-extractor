"""Unit tests for ae.ingestion.cli dataset isolation and backward compatibility (F5)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from ae.ingestion import cli as ingestion_cli

_REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs" / "frozen_project"


def _write_test_config_dir(
    config_dir: Path, raw_pdfs: Path, interim_dir: Path, ds_root_parent: Path
) -> None:
    shutil.copytree(_REPO_CONFIG_DIR, config_dir, dirs_exist_ok=True)
    core_path = config_dir / "core.yaml"
    core_data = yaml.safe_load(core_path.read_text(encoding="utf-8"))
    core_data["paths"]["pdf_dir"] = str(raw_pdfs)
    core_data["paths"]["ingestion_dir"] = str(interim_dir)
    core_data["paths"]["datasets_root"] = str(ds_root_parent)
    core_data["paths"]["schema_file"] = str(config_dir / "schema.yaml")
    core_data["paths"]["baseline_prompt_file"] = str(config_dir / "baseline_instruction.txt")
    core_path.write_text(yaml.safe_dump(core_data, sort_keys=False), encoding="utf-8")

    ing_path = config_dir / "ingestion.yaml"
    ing_data = yaml.safe_load(ing_path.read_text(encoding="utf-8"))
    ing_data["ingestion"]["ingestion_dir"] = str(interim_dir)
    ing_path.write_text(yaml.safe_dump(ing_data, sort_keys=False), encoding="utf-8")


def _fake_use_case(captured_requests: list[object], doc_name: str):
    class _FakeUseCase:
        def __init__(self, document_repo: object) -> None:
            self.document_repo = document_repo

        def execute(self, request: object) -> object:
            captured_requests.append(request)
            resp = MagicMock()
            resp.success = True
            resp.documents_parsed = 1
            resp.documents_skipped = 0
            resp.total_documents = 1
            resp.failed_documents = 0
            resp.results = [MagicMock(success=True, file_path=doc_name, error=None)]
            return resp

    return _FakeUseCase


@pytest.mark.unit
def test_ingestion_cli_dataset_flag_resolves_dataset_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config"
    datasets_root = tmp_path / "datasets"
    ds_root = datasets_root / "nano"
    ds_pdfs = ds_root / "pdf"
    ds_pdfs.mkdir(parents=True, exist_ok=True)
    (ds_pdfs / "sample.pdf").write_bytes(b"%PDF-1.4\n")

    global_raw = tmp_path / "global_raw"
    global_raw.mkdir(parents=True, exist_ok=True)
    global_interim = tmp_path / "global_interim"
    _write_test_config_dir(config_dir, global_raw, global_interim, datasets_root)

    captured_requests: list[object] = []
    monkeypatch.setattr(
        ingestion_cli,
        "IngestDocumentsUseCase",
        _fake_use_case(captured_requests, "sample.pdf"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ae-ingest",
            "--config",
            str(config_dir),
            "--dataset",
            "nano",
            "--dataset-root",
            str(ds_root),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        ingestion_cli.main()
    assert exc_info.value.code == 0
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.input_paths == [(ds_pdfs / "sample.pdf").resolve()]
    assert req.output_dir.resolve() != global_interim.resolve()
    assert "nano" in req.output_dir.parts


@pytest.mark.unit
def test_ingestion_cli_missing_dataset_root_fails_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "config"
    global_raw = tmp_path / "global_raw"
    global_raw.mkdir(parents=True, exist_ok=True)
    _write_test_config_dir(
        config_dir, global_raw, tmp_path / "global_interim", tmp_path / "datasets"
    )

    missing_root = tmp_path / "does_not_exist"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ae-ingest",
            "--config",
            str(config_dir),
            "--dataset",
            "missing_ds",
            "--dataset-root",
            str(missing_root),
        ],
    )

    with patch("ae.ingestion.cli.IngestDocumentsUseCase") as mock_uc:
        with pytest.raises(SystemExit) as exc_info:
            ingestion_cli.main()
        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Dataset root directory does not exist" in captured.err + captured.out
        mock_uc.assert_not_called()


@pytest.mark.unit
def test_ingestion_cli_default_dataset_none_is_backward_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config"
    shutil.copytree(_REPO_CONFIG_DIR, config_dir, dirs_exist_ok=True)
    ds_name = yaml.safe_load((config_dir / "core.yaml").read_text(encoding="utf-8"))["paths"][
        "dataset"
    ]
    ds_pdfs = tmp_path / "data" / "datasets" / ds_name / "pdf"
    ds_pdfs.mkdir(parents=True, exist_ok=True)
    (ds_pdfs / "default_ds.pdf").write_bytes(b"%PDF-1.4\n")
    expected_interim = tmp_path / "data" / "interim" / ds_name / "ingestion"

    captured_requests: list[object] = []
    monkeypatch.setattr(
        ingestion_cli,
        "IngestDocumentsUseCase",
        _fake_use_case(captured_requests, "default_ds.pdf"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["ae-ingest", "--config", str(config_dir)],
    )

    with pytest.raises(SystemExit) as exc_info:
        ingestion_cli.main()
    assert exc_info.value.code == 0
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert [p.name for p in req.input_paths] == ["default_ds.pdf"]
    assert req.output_dir.resolve() == expected_interim.resolve()
