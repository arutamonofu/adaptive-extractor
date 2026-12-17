"""Unit tests for Milestone M2 ingestion decoupling, stage fingerprinting, and oracle upgrades."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pymupdf as fitz
import pytest

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
    MoleculeValidationConfig,
)
from ae.core.schema.config import resolve_visual_domain_profile
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    ChartParseResult,
    ChemicalEntity,
    Manifest,
    ManifestVisual,
    PageLocalization,
    VisualBox,
    VisualDecomposition,
)
from ae.ingestion.parsers.gemini.stages import ocsr_oracle
from ae.ingestion.parsers.gemini.stages.context import extract_local_text_context
from ae.ingestion.parsers.gemini.stages.manifest_visuals import build_manifest_system_instruction
from ae.ingestion.parsers.gemini.stages.parse_visuals import compose_parse_prompt
from ae.ingestion.parsers.gemini.stages.rdkit_validation import validate_and_correct_entities
from ae.ingestion.service import VisualParsingService


@pytest.mark.unit
def test_f6_no_eager_chemistry_imports_on_module_load() -> None:
    script = (
        "import sys\n"
        "import ae.ingestion.service\n"
        "import ae.ingestion.parsers.gemini.stages.parse_visuals\n"
        "assert 'ae.ingestion.parsers.gemini.stages.ocsr_oracle' not in sys.modules\n"
        "assert 'ae.ingestion.parsers.gemini.stages.rdkit_validation' not in sys.modules\n"
        "import ae.ingestion.parsers.gemini.stages.ocsr_oracle\n"
        "assert 'ae.core.schema.domain_tools.chemistry' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.unit
def test_f6_context_extraction_disables_organic_callouts_when_flag_false() -> None:
    filler = ("Morphology characterization paragraph without compound callouts. " * 60).strip()
    md_text = (
        "<!-- document_id: doc1 -->\n\n"
        "1a (2-chloro-6-fluorophenyl) HRMS calcd for C12H10ClFO: 224.04.\n\n"
        f"{filler}\n\n"
        "Introduction mentions Figure 1 for nanoparticle morphology.\n\n"
        '<visual id="Figure_1">Compound 1a TEM image</visual>\n\n'
        "Mean particle size is 12 nm.\n"
    )
    ctx_off = extract_local_text_context(
        md_text,
        "Figure_1",
        caption_map={"Figure_1": "Compound 1a TEM image"},
        enable_chemistry_callouts=False,
    )
    ctx_on = extract_local_text_context(
        md_text,
        "Figure_1",
        caption_map={"Figure_1": "Compound 1a TEM image"},
        enable_chemistry_callouts=True,
    )
    assert "Figure 1" in ctx_off
    assert "Mean particle size is 12 nm" in ctx_off
    assert "In-text callouts:" not in ctx_off
    assert "In-text callouts:" in ctx_on


@pytest.mark.unit
def test_f6_parse_prompt_gates_markush_and_supports_microscopy_and_mixed() -> None:
    nano_profile = resolve_visual_domain_profile("nanomaterials")
    mol_vis = ManifestVisual(id="Figure_1", type="molecular_structure", description="Ligand")
    prompt_no_markush, _ = compose_parse_prompt(
        mol_vis,
        "Ligand structure",
        1,
        visual_domain_profile=nano_profile,
    )
    assert "Markush" not in prompt_no_markush

    micro_vis = ManifestVisual(id="Figure_2", type="microscopy", description="SEM micrograph")
    micro_prompt, micro_schema = compose_parse_prompt(
        micro_vis,
        "SEM micrograph with 100 nm scale bar",
        1,
        visual_domain_profile=nano_profile,
    )
    assert micro_schema is ChartParseResult
    assert "microscopy/characterization image" in micro_prompt

    mixed_vis = ManifestVisual(id="Figure_3", type="mixed", description="Composite data")
    mixed_prompt, _ = compose_parse_prompt(
        mixed_vis,
        "Composite data",
        1,
        visual_domain_profile=nano_profile,
    )
    assert "quantitative data" in mixed_prompt


@pytest.mark.unit
def test_f8_manifest_instruction_retains_microscopy_only_when_profile_allows() -> None:
    nano_sys = build_manifest_system_instruction(
        visual_domain_profile="nanomaterials",
    ).lower()
    organic_sys = build_manifest_system_instruction(
        visual_domain_profile="organic_molecules",
    ).lower()
    discard_nano = nano_sys.split("**discard", 1)[-1].split("\n", 1)[0]
    discard_org = organic_sys.split("**discard", 1)[-1].split("\n", 1)[0]
    assert "microscopy" not in discard_nano
    assert "microscopy" in nano_sys
    assert "microscopy" in discard_org


@pytest.mark.unit
def test_f7_stage_meta_fingerprint_invalidation_and_corrupt_meta(tmp_path: Path) -> None:
    am = ArtifactManager("doc_fp", base_dir=tmp_path)
    cfg_a = IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-2.5-flash"))
    )
    cfg_b = IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-2.5-pro"))
    )
    fp_a = build_stage_fingerprint("manifest_visuals", cfg_a, visual_domain_profile="nanomaterials")
    fp_b = build_stage_fingerprint("manifest_visuals", cfg_b, visual_domain_profile="nanomaterials")

    am.save_json(am.manifest_json_path, {"visuals": [], "discarded_ids": []})
    assert not am.is_stage_cache_valid("manifest_visuals", fingerprint=fp_a)
    assert not am.has_valid_stage_meta("manifest_visuals", fp_a)  # fail-closed without meta

    am.write_stage_meta("manifest_visuals", fp_a)
    assert am.is_stage_cache_valid("manifest_visuals", fingerprint=fp_a)
    assert not am.is_stage_cache_valid("manifest_visuals", fingerprint=fp_b)
    assert not am.has_valid_stage_meta("manifest_visuals", fp_b)

    am.stage_meta_path("manifest_visuals").write_text("{broken json", encoding="utf-8")
    assert not am.is_stage_cache_valid("manifest_visuals", fingerprint=fp_a)
    assert not am.has_valid_stage_meta("manifest_visuals", fp_a)

    am.write_stage_meta("manifest_visuals", fp_a)
    payload = json.loads(am.stage_meta_path("manifest_visuals").read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    am.stage_meta_path("manifest_visuals").write_text(json.dumps(payload), encoding="utf-8")
    assert not am.has_valid_stage_meta("manifest_visuals", fp_a)


@pytest.mark.unit
def test_f6_f7_service_skips_chemistry_and_writes_stage_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Figure 1 TEM micrograph")
    pdf_path = pdf_dir / "nano_doc.pdf"
    doc.save(str(pdf_path))
    doc.close()

    ing_dir = tmp_path / "ingestion"
    am = ArtifactManager("nano_doc", base_dir=ing_dir)
    am.save_json(
        am.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(
                    id="Figure_1",
                    type="microscopy",
                    pages=[1],
                    description="TEM image",
                )
            ]
        ),
    )
    am.save_json(
        am.placeholders_json_path,
        [
            {
                "id": "Figure_1",
                "caption": "TEM image",
                "page": 1,
                "original_tag": '<visual id="Figure_1"/>',
            }
        ],
    )
    am.save_text(am.document_md_path, '<visual id="Figure_1" type="microscopy">\n\n</visual>')

    monkeypatch.setattr(
        "ae.ingestion.service.localize_page",
        lambda *_a, **_kw: PageLocalization(
            page=1,
            boxes=[VisualBox(id="Figure_1", box_2d=[50, 50, 500, 500], found=True)],
        ),
    )
    monkeypatch.setattr(
        "ae.ingestion.service.decompose_visual",
        lambda *_a, **_kw: VisualDecomposition(
            visual_id="Figure_1",
            mode="single",
            single_type="microscopy",
            elements=[],
        ),
    )

    class _FakeClient:
        def doc_scope(self, _doc_name: str):
            from contextlib import nullcontext

            return nullcontext()

        def generate_structured(self, *_a, **_kw):
            return ChartParseResult(
                visual_id="Figure_1",
                chart_type="TEM",
                data_table="| Size | 12 nm |",
                status="success",
            )

    cfg = IngestionConfig(
        ingestion_dir=ing_dir,
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-2.5-flash")),
    )
    svc = VisualParsingService(
        config=cfg,
        pdf_dir=pdf_dir,
        ingestion_dir=ing_dir,
        visual_domain_profile="nanomaterials",
    )
    svc._client = _FakeClient()

    def _boom_consistency(*_a, **_kw):
        raise AssertionError("check_cross_visual_label_consistency should be skipped")

    monkeypatch.setattr(
        "ae.ingestion.service.check_cross_visual_label_consistency",
        _boom_consistency,
    )
    records = svc.parse_visuals("nano_doc", ["Figure_1"])
    assert records["Figure_1"].status == "success"
    assert am.stage_meta_path("segment_and_crop_visuals_elements").exists()
    assert am.stage_meta_path("parse_visuals").exists()


@pytest.mark.unit
def test_f9_timeout_cleanup_owned_by_worker_not_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", OrderedDict())
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _cmd: "/usr/bin/java")

    worker_done = threading.Event()
    recorded_tmp: list[str] = []
    existed_after_timeout: list[bool] = []

    def _slow_py2opsin(names: list[str], **kwargs: object) -> list[str]:
        fpath = str(kwargs["tmp_fpath"])
        recorded_tmp.append(fpath)
        assert Path(fpath).exists()
        time.sleep(0.15)
        existed_after_timeout.append(Path(fpath).exists())
        worker_done.set()
        return ["C"] * len(names)

    monkeypatch.setitem(sys.modules, "py2opsin", SimpleNamespace(py2opsin=_slow_py2opsin))
    out = ocsr_oracle._resolve_iupac_via_opsin(["methane_timeout_probe"], timeout_s=0.02)
    assert out["methane_timeout_probe"] is None
    assert worker_done.wait(timeout=2.0)
    assert existed_after_timeout == [True]
    time.sleep(0.05)
    assert recorded_tmp and not Path(recorded_tmp[0]).exists()


@pytest.mark.unit
def test_f10_chembl_threshold_and_exemptions_respected() -> None:
    from rdkit import Chem

    macrocycle = Chem.MolFromSmiles("C1C=CCCCCCCCCC1")
    carbene = Chem.MolFromSmiles("CN(C)[C]=N")
    assert macrocycle is not None and carbene is not None

    assert ocsr_oracle.check_chembl_structure_detailed(macrocycle, severity_threshold=5)
    assert not ocsr_oracle.check_chembl_structure_detailed(
        macrocycle, severity_threshold=5, exempt_macrocycles=True
    )
    assert not ocsr_oracle.check_chembl_structure_detailed(macrocycle, severity_threshold=6)

    assert ocsr_oracle.check_chembl_structure_detailed(carbene, severity_threshold=5)
    assert not ocsr_oracle.check_chembl_structure_detailed(
        carbene, severity_threshold=5, exempt_carbenes=True
    )

    ent = ChemicalEntity(label="mac1", smiles="C1C=CCCCCCCCCC1")
    cfg = IngestionConfig(
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-2.5-flash"),
            molecules=MoleculeValidationConfig(
                validate_rdkit=True,
                enable_ocsr_oracle=True,
                enable_chembl_checks=True,
                chembl_exempt_macrocycles=True,
            ),
        )
    )
    entities, _ = validate_and_correct_entities([ent], [], None, cfg)
    assert entities[0].provenance_status != "mismatch_flagged"


@pytest.mark.unit
def test_f11_same_connectivity_coordination_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from rdkit import Chem

    mol_a = Chem.MolFromSmiles("[Cu+2]([NH3])([NH3])")
    mol_b = Chem.MolFromSmiles("[Cu+2](N)(N)")
    mol_c = Chem.MolFromSmiles("[Cu+2](O)(O)")
    assert mol_a is not None and mol_b is not None and mol_c is not None

    monkeypatch.setattr(Chem, "MolToInchiKey", lambda _m: "")
    assert ocsr_oracle.same_connectivity(mol_a, mol_b)
    assert not ocsr_oracle.same_connectivity(mol_a, mol_c)


@pytest.mark.unit
def test_f12_formulas_compatible_hydrates_salts_and_coordination() -> None:
    assert ocsr_oracle.formulas_compatible("C10H12N2O", "C10H12N2O·2H2O")
    assert ocsr_oracle.formulas_compatible("C10H12N2O", "C10H12N2O·nH2O")
    assert ocsr_oracle.formulas_compatible("C10H14ClN2O", "C10H12N2O·HCl")
    assert ocsr_oracle.formulas_compatible("C10H8N2", "C10H8FeN2", metal="Fe")
    assert not ocsr_oracle.formulas_compatible("C10H8N2", "C10H8FeN2", metal="Cu")
    assert ocsr_oracle.smiles_formula_compatible(
        "c1ccc(cc1)[N](->[Cu])c2ccccc2",
        "C12H11CuN",
        allow_coordination_complexes=True,
    )


@pytest.mark.unit
def test_bug056_parse_visuals_fingerprint_includes_vicor_and_subdir() -> None:
    cfg_a = IngestionConfig(
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                visual_roundtrip_mode="unverified_risky",
                visual_roundtrip_min_chain_carbons=6,
                visual_roundtrip_min_heavy_atoms=35,
            ),
        )
    )
    cfg_b = IngestionConfig(
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                visual_roundtrip_mode="all_unverified",
                visual_roundtrip_min_chain_carbons=6,
                visual_roundtrip_min_heavy_atoms=20,
            ),
        )
    )
    fp_a = build_stage_fingerprint("parse_visuals", cfg_a)
    fp_b = build_stage_fingerprint("parse_visuals", cfg_b)
    fp_custom_sub = build_stage_fingerprint("parse_visuals", cfg_a, parse_visuals_subdir="04_alt")
    assert fp_a != fp_b
    assert fp_a != fp_custom_sub
    assert fp_custom_sub["parse_visuals_subdir"] == "04_alt"

