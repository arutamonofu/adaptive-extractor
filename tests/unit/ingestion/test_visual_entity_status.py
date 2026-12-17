"""Tests for the ingestion side of the structured visual-entity status registry."""

from __future__ import annotations

from pathlib import Path

from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.schemas import (
    ChemicalEntity,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PipelineSummary,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import run_render


def test_run_render_writes_problematic_visual_entity_status_registry(tmp_path: Path) -> None:
    am = ArtifactManager("status_render_doc", base_dir=tmp_path / "ing")
    am.save_json(am.placeholders_json_path, [{"id": "Scheme_1", "caption": "S1"}])
    raw_md = '<visual id="Scheme_1" />'
    manifest = Manifest(
        visuals=[
            ManifestVisual(
                id="Scheme_1",
                type="molecular_structure",
                pages=[1],
                description="S1",
            )
        ]
    )
    parsed = {
        "Scheme_1": MolecularParseResult(
            entities=[
                ChemicalEntity(
                    label="1a",
                    smiles="C1CC(",
                    smiles_valid=False,
                    rdkit_error="SMILES Parse Error",
                    provenance_status="mismatch_flagged",
                    oracle_notes="RDKit parse failed",
                ),
                ChemicalEntity(
                    label="2a",
                    smiles="CCO",
                    provenance_status="mismatch_flagged",
                    oracle_notes="Formula mismatch",
                ),
                ChemicalEntity(label="3a", smiles="CCC"),
            ]
        )
    }

    rendered, summary = run_render(raw_md, manifest, parsed, am)

    # Raw markdown keeps the human-readable comment and telemetry count.
    assert "<!-- oracle_notes:" in rendered
    assert summary.mismatch_flagged_smiles == 2
    persisted_summary = PipelineSummary.model_validate(am.load_json(am.summary_json_path))
    assert persisted_summary.mismatch_flagged_smiles == 2

    # The sidecar contains only problematic entries, with generic defect fields.
    data = am.load_json(am.visual_entity_status_path)
    assert data["schema_version"] == 1
    assert data["doc_id"] == "status_render_doc"
    by_entity = {entry["entity_id"]: entry for entry in data["entries"]}
    assert set(by_entity) == {"1a", "2a"}
    assert by_entity["1a"]["visual_id"] == "Scheme_1"
    assert by_entity["1a"]["valid"] is False
    assert by_entity["1a"]["mismatch"] is True
    assert by_entity["1a"]["code"] == "invalid_value"
    assert by_entity["2a"]["valid"] is True
    assert by_entity["2a"]["mismatch"] is True
    assert by_entity["2a"]["code"] == "verification_mismatch"
