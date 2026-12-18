"""Unit tests for VisualParsingService and visual parsing tool."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.core.schema.config import VisualDomainProfileConfig
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    ChartParseResult,
    ChemicalEntity,
    ElementLocalizationResult,
    ElementManifestItem,
    ElementSelectionResult,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    TableParseResult,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.parsers.gemini.stages.parse_visuals import (
    compose_parse_prompt,
    parse_single_visual,
    run_parse_visuals,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import render_composite_block
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import _compute_target_dpi
from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
    detect_visual_parse_silent_error,
)
from ae.ingestion.service import VisualParsingService
from ae.ingestion.tool import make_visual_parsing_tool


@pytest.fixture
def mock_ingestion_config(tmp_path):
    return IngestionConfig(
        provider="gemini",
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(
                model="gemini-3.8-flash",
                temperature=0.0,
            ),
        ),
    )




def _seed_valid_stage_meta(artifacts: ArtifactManager, cfg: IngestionConfig) -> None:
    """Stamp valid Stage 03/04 metadata so pre-seeded fixtures count as cache hits."""
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint("segment_and_crop_visuals_elements", cfg),
    )
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals",
            cfg,
            parse_visuals_subdir=artifacts.parse_dir.name,
        ),
    )

def test_make_visual_parsing_tool_signature():
    service = MagicMock(spec=VisualParsingService)
    tool = make_visual_parsing_tool("doc_123", service=service)
    assert tool.name == "parse_visuals"
    assert "visuals" in tool.description.lower()


def test_tool_invocation_calls_service():
    service = MagicMock(spec=VisualParsingService)
    service.parse_visuals.return_value = {
        "Figure_1": VisualParseRecord(
            visual_id="Figure_1",
            status="success",
            mode="single",
            rendered_markdown="| Col A | Col B |\n| --- | --- |\n| 1 | 2 |",
        )
    }

    tool = make_visual_parsing_tool("doc_123", service=service)
    output = tool.invoke({"visual_ids": ["Figure_1"]})

    service.parse_visuals.assert_called_once_with("doc_123", ["Figure_1"])
    assert '<visual id="Figure_1">' in output
    assert "| Col A | Col B |" in output
    assert "</visual>" in output


def test_service_cached_parse(tmp_path, mock_ingestion_config):
    doc_id = "test_doc"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    parsed_visuals_dir = artifacts.parsed_visuals_dir
    parsed_visuals_dir.mkdir(parents=True, exist_ok=True)

    # Put a cached parse record
    rec = VisualParseRecord(
        visual_id="Table_1",
        status="success",
        mode="single",
        rendered_markdown="| A | B |\n|---|---|\n| 1 | 2 |",
    )
    (parsed_visuals_dir / "Table_1.json").write_text(rec.model_dump_json(), encoding="utf-8")
    _seed_valid_stage_meta(artifacts, mock_ingestion_config)

    # Put a markdown file with manifest stub
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    doc_md.write_text(
        "<!-- document_id: test_doc -->\n\n"
        "Some text before\n\n"
        '<visual id="Table_1" type="table">\n'
        "Table 1. Experimental data\n"
        "> Table 1 description\n"
        "</visual>\n\n"
        "Some text after",
        encoding="utf-8",
    )

    pdf_dummy = tmp_path / "test_doc.pdf"
    pdf_dummy.write_bytes(b"%PDF-1.4 dummy")

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )

    results = service.parse_visuals(doc_id, ["Table_1"])
    assert "Table_1" in results
    assert results["Table_1"].status == "success"

    # Verify markdown in-place update
    updated_md = doc_md.read_text(encoding="utf-8")
    assert '<visual id="Table_1" type="table">' in updated_md
    assert "| A | B |" in updated_md
    assert "> Table 1 description" not in updated_md


def test_render_composite_block_molecular_assembly():
    decomp = VisualDecomposition(
        mode="composite",
        composition_template=(
            "<element id=\"mol_1\" /> + <element id=\"mol_2\" /> -> <element id=\"mol_3\" />"
        ),
        elements=[
            ElementManifestItem(
                element_id="mol_1", type="molecular_structure", label="1", description="Reactant 1"
            ),
            ElementManifestItem(
                element_id="mol_2", type="molecular_structure", label="2", description="Reactant 2"
            ),
            ElementManifestItem(
                element_id="mol_3",
                type="molecular_structure",
                label="3a-3b",
                description="Products",
            ),
        ],
    )

    element_results = {
        "mol_1": MolecularParseResult(
            status="success",
            entities=[ChemicalEntity(label="1", smiles="CC", role="starting_material")],
        ),
        "mol_2": MolecularParseResult(
            status="success",
            entities=[ChemicalEntity(label="2", smiles="NN", role="starting_material")],
        ),
        "mol_3": MolecularParseResult(
            status="success",
            entities=[
                ChemicalEntity(label="3a", smiles="CCN", role="target_product"),
                ChemicalEntity(label="3b", smiles="CCNN", role="target_product"),
            ],
        ),
    }

    rendered = render_composite_block(decomp, element_results)

    # Narrative reaction equation should have clean bold labels
    assert "**1** + **2** -> **3a-3b**" in rendered

    # Unified deduplicated entities table rendered at the bottom
    assert "**Chemical Entities Registry:**" in rendered
    assert "| **1** | `CC` |" in rendered
    assert "| **2** | `NN` |" in rendered
    assert "| **3a** | `CCN` |" in rendered
    assert "| **3b** | `CCNN` |" in rendered


def test_compose_parse_prompt_includes_panel_label_focus():
    vis = ManifestVisual(
        id="mol_5a_5f",
        type="molecular_structure",
        description="Azide sulfonamide intermediates 5a-5f with shared R-group legend a-f",
        panel_label="5a-5f",
    )
    prompt, schema = compose_parse_prompt(vis, caption="Scheme 2", crops_count=2)
    assert schema == MolecularParseResult
    assert "Focus: Extract ONLY the chemical entity/series for label '5a-5f'" in prompt
    assert "Multiple cropped images are provided" in prompt


def test_render_composite_block_mixed_chart_and_molecules():
    decomp = VisualDecomposition(
        mode="composite",
        composition_template=(
            "Panel A:\n"
            "<element id=\"chart_a\" />\n"
            "\n"
            "Panel B: Lead <element id=\"mol_b\" />"
        ),
        elements=[
            ElementManifestItem(
                element_id="chart_a", type="chart", label="(a)", description="Dose-response plot"
            ),
            ElementManifestItem(
                element_id="mol_b",
                type="molecular_structure",
                label="6a",
                description="Structure of 6a",
            ),
        ],
    )
    element_results = {
        "chart_a": ChartParseResult(
            status="success",
            content="**MIC Comparison**\n\n| Compound | MIC |\n| :--- | :--- |\n| 6a | 64 |",
        ),
        "mol_b": MolecularParseResult(
            status="success",
            entities=[
                ChemicalEntity(label="6a", smiles="c1ccccc1"),
                ChemicalEntity(label="6a", smiles="c1ccccc1"),  # duplicate
            ],
        ),
    }

    rendered = render_composite_block(decomp, element_results)
    assert "**MIC Comparison**" in rendered
    assert "| Compound | MIC |" in rendered
    assert "Panel B: Lead **6a**" in rendered
    assert rendered.count("| **6a** | `c1ccccc1` |") == 1


def test_table_and_chart_schema_pruning():
    t_schema = TableParseResult.model_json_schema()
    assert list(t_schema["properties"].keys()) == [
        "table_format",
        "headers",
        "table_body",
        "footnotes",
    ]
    assert "status" not in t_schema["properties"]
    assert "content" not in t_schema["properties"]
    assert "warnings" not in t_schema["properties"]

    c_schema = ChartParseResult.model_json_schema()
    assert list(c_schema["properties"].keys()) == [
        "chart_type",
        "x_axis",
        "y_axis",
        "series_names",
        "data_table",
        "annotations",
    ]
    assert "status" not in c_schema["properties"]
    assert "content" not in c_schema["properties"]
    assert "warnings" not in c_schema["properties"]
    assert "$defs" not in c_schema

    # Verify automatic content synthesis and legacy backward compatibility
    tbl = TableParseResult(
        table_format="markdown",
        headers=["Comp", "MIC"],
        table_body="| Comp | MIC |\n|---|---|\n| 1a | 4 |",
        footnotes=["a: S. aureus N315"],
    )
    assert "| 1a | 4 |" in tbl.content
    assert "a: S. aureus N315" in tbl.content
    legacy_tbl = TableParseResult(content="| A | B |\n|---|---|\n| 1 | 2 |")
    assert legacy_tbl.table_body == "| A | B |\n|---|---|\n| 1 | 2 |"

    m_schema = ManifestVisual.model_json_schema()
    assert "contains_types" not in m_schema["properties"]


def test_compute_target_dpi_adaptive_upscale(mock_ingestion_config):
    import pymupdf as fitz

    crop_cfg = mock_ingestion_config.gemini.crop
    # Small 100x60 pt atom rect -> long side = 100 pt -> (2000 * 72) / 100 = 1440 -> clamped to
    # max_dpi=1200
    small_rect = fitz.Rect(0, 0, 100, 60)
    dpi = _compute_target_dpi(small_rect, crop_cfg, default_base_dpi=400)
    assert dpi == 1200


def test_molecular_parse_result_schema_pruning_and_backward_compatibility():
    schema = MolecularParseResult.model_json_schema()
    props = schema.get("properties", {})
    # Only entities should be exposed in root schema properties
    assert "entities" in props
    assert "reactions" not in props
    assert "scheme_type" not in props
    assert "summary" not in props
    assert "warnings" not in props
    assert "scaffold_smiles" not in props
    assert "status" not in props

    entity_props = schema.get("$defs", {}).get("ChemicalEntity", {}).get("properties", {})
    # Only label, smiles, and attachment_points should be exposed in ChemicalEntity
    assert "label" in entity_props
    assert "smiles" in entity_props
    assert "attachment_points" in entity_props
    assert "substituents" not in entity_props
    assert "notes" not in entity_props
    assert "name" not in entity_props
    assert "role" not in entity_props
    assert "smiles_valid" not in entity_props
    assert "rdkit_error" not in entity_props

    # Backward compatibility: can load legacy JSON with old fields via extra='ignore'
    legacy_json = {
        "status": "success",
        "scheme_type": "markush_series",
        "summary": "Some scheme",
        "scaffold_smiles": "c1ccccc1",
        "reactions": [{"step_id": "1", "reactants": ["A"], "products": ["B"]}],
        "warnings": ["warn"],
        "entities": [
            {
                "label": "1a",
                "name": "benzene",
                "smiles": "c1ccccc1",
                "role": "target_product",
                "substituents": [{"group": "R", "value": "H"}],
                "notes": "MIC = 5",
            }
        ],
    }
    obj = MolecularParseResult.model_validate(legacy_json)
    assert obj.status == "success"
    assert len(obj.entities) == 1
    assert obj.entities[0].label == "1a"
    assert obj.entities[0].smiles == "c1ccccc1"


def test_molecular_parse_result_invalid_smiles_property():
    res = MolecularParseResult(
        entities=[
            ChemicalEntity(label="1", smiles="c1ccccc1", smiles_valid=True),
            ChemicalEntity(
                label="2", smiles="INVALID@@", smiles_valid=False, rdkit_error="Parse error"
            ),
        ]
    )
    assert hasattr(res, "invalid_smiles")
    invalids = res.invalid_smiles
    assert len(invalids) == 1
    assert invalids[0] == {"label": "2", "smiles": "INVALID@@", "error": "Parse error"}


def test_render_composite_block_clean_registry_table():
    decomp = VisualDecomposition(
        mode="composite",
        composition_template="Scheme: <element id='m1' />",
        elements=[
            ElementManifestItem(
                element_id="m1", type="molecular_structure", label="1a-1b", description="Compounds"
            ),
        ],
    )
    element_results = {
        "m1": MolecularParseResult(
            entities=[
                ChemicalEntity(label="1a", smiles="CC"),
                ChemicalEntity(label="1b", smiles="CCO"),
            ]
        )
    }
    rendered = render_composite_block(decomp, element_results)
    assert "**Chemical Entities Registry:**" in rendered
    assert "| Label | SMILES |" in rendered
    assert "| :--- | :--- |" in rendered
    assert "| **1a** | `CC` |" in rendered
    assert "| **1b** | `CCO` |" in rendered


def test_unparsed_visuals_detection():
    from ae.ingestion.parsers.gemini.stages.render_markdown import (
        extract_unparsed_visual_ids,
        has_unparsed_visuals,
    )

    doc_mixed = (
        "# Document\n\n"
        '<visual id="Table_1" type="table">\n'
        "Table 1. Experimental yields\n"
        "> Summary of yields for 1a-1d\n"
        "</visual>\n\n"
        "Some text in between.\n\n"
        '<visual id="Figure_1" type="chart">\n'
        "| Compound | IC50 |\n| :--- | :--- |\n| 1a | 10 nM |\n"
        "</visual>\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Scheme 1. Synthesis\n"
        "> Synthesis of compounds 1a-1d\n"
        "</visual>"
    )

    assert has_unparsed_visuals(doc_mixed) is True
    unparsed = extract_unparsed_visual_ids(doc_mixed)
    assert unparsed == ["Table_1", "Scheme_1"]
    assert "Figure_1" not in unparsed

    doc_all_parsed = (
        '<visual id="Table_1" type="table">\n'
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        "</visual>"
    )
    assert has_unparsed_visuals(doc_all_parsed) is False
    assert extract_unparsed_visual_ids(doc_all_parsed) == []


def test_tool_invocation_with_target_hint():
    service = MagicMock(spec=VisualParsingService)
    service.parse_visuals.return_value = {
        "Scheme_2": VisualParseRecord(
            visual_id="Scheme_2",
            status="partial",
            mode="composite",
            rendered_markdown=(
                "**4** + **5a-5f** --> **6a-6f**\n"
                "\n"
                "**Chemical Entities Registry:**\n"
                "| Label | SMILES |\n"
                "| :--- | :--- |\n"
                "| **6a** | `c1ccccc1` |"
            ),
            parsed_element_ids=["mol_6a_6f"],
            unparsed_element_ids=["mol_4", "mol_5a_5f"],
        )
    }

    tool = make_visual_parsing_tool("doc_test", service=service)
    output = tool.invoke({"visual_ids": ["Scheme_2"], "target_hint": "products 6a-6f"})

    service.parse_visuals.assert_called_once_with(
        "doc_test", ["Scheme_2"], target_hint="products 6a-6f"
    )
    assert '<visual id="Scheme_2">' in output
    assert "c1ccccc1" in output


def test_render_composite_block_with_unparsed_elements():
    decomp = VisualDecomposition(
        mode="composite",
        composition_template=(
            "<element id=\"mol_1\" /> + <element id=\"mol_2\" /> --> <element id=\"mol_3\" />"
        ),
        elements=[
            ElementManifestItem(
                element_id="mol_1", type="molecular_structure", label="1", description="Reactant 1"
            ),
            ElementManifestItem(
                element_id="mol_2", type="molecular_structure", label="2", description="Reactant 2"
            ),
            ElementManifestItem(
                element_id="mol_3", type="molecular_structure", label="3", description="Product 3"
            ),
        ],
    )
    # Only mol_3 is parsed
    element_results = {
        "mol_3": MolecularParseResult(
            entities=[ChemicalEntity(label="3", smiles="CCC")]
        )
    }

    rendered = render_composite_block(decomp, element_results, visual_id="Scheme_9")
    assert (
        "<element id=\"Scheme_9/mol_1\" label=\"1\" type=\"molecular_structure\">[Unparsed: "
        "Reactant 1]</element>"
        in rendered
    )
    assert (
        "<element id=\"Scheme_9/mol_2\" label=\"2\" type=\"molecular_structure\">[Unparsed: "
        "Reactant 2]</element>"
        in rendered
    )
    assert "**3**" in rendered
    assert "| **3** | `CCC` |" in rendered


def test_unparsed_elements_detection_with_partial_visual():
    from ae.ingestion.parsers.gemini.stages.render_markdown import (
        extract_unparsed_visual_ids,
        has_unparsed_visuals,
    )

    doc_partial = (
        "# Results\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "<element id=\"Scheme_1/mol_1\" label=\"1\" type=\"molecular_structure\">[Unparsed: "
        "Reactant 1]</element> --> **2**\n"
        "\n"
        "**Chemical Entities Registry:**\n"
        "| Label | SMILES |\n"
        "| :--- | :--- |\n"
        "| **2** | `CC` |\n"
        "</visual>"
    )

    assert has_unparsed_visuals(doc_partial) is True
    unparsed = extract_unparsed_visual_ids(doc_partial)
    assert unparsed == ["Scheme_1/mol_1"]

    # Also verify backward compatibility with legacy <atom ...> tags
    doc_legacy = (
        '<visual id="Scheme_2" type="molecular_structure">\n'
        "<atom id=\"Scheme_2/mol_4\" label=\"4\" type=\"molecular_structure\">[Unparsed: Reactant "
        "4]</atom>\n"
        '</visual>'
    )
    assert has_unparsed_visuals(doc_legacy) is True
    assert extract_unparsed_visual_ids(doc_legacy) == ["Scheme_2/mol_4"]


def test_select_elements_by_hint_heuristic_and_llm():
    from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
        select_elements_by_hint,
    )

    elements = [
        ElementManifestItem(
            element_id="mol_4",
            type="molecular_structure",
            label="4",
            description="Reactant 4 alkyne",
        ),
        ElementManifestItem(
            element_id="mol_5a_5f",
            type="molecular_structure",
            label="5a-5f",
            description="Azide intermediate 5a-5f",
        ),
        ElementManifestItem(
            element_id="mol_6a_6f",
            type="molecular_structure",
            label="6a-6f",
            description="Hybrid products 6a-6f",
        ),
    ]

    # Test 1: Heuristic match on label "6a"
    res1 = select_elements_by_hint(None, "Scheme_2", elements, "target products 6a-6f", None)
    assert res1 == ["mol_6a_6f"]

    # Test 2: Heuristic match on element_id "mol_4"
    res2 = select_elements_by_hint(None, "Scheme_2", elements, "only mol_4", None)
    assert res2 == ["mol_4"]

    # Test 3: LLM fallback when label/id is not verbatim in hint
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = ElementSelectionResult(
        selected_element_ids=["mol_6a_6f"]
    )
    res3 = select_elements_by_hint(
        mock_client, "Scheme_2", elements, "antibacterial conjugates with MIC", None
    )
    assert res3 == ["mol_6a_6f"]
    mock_client.generate_structured.assert_called_once()


def test_strip_pdf_extension():
    from ae.ingestion.service import strip_pdf_extension

    assert strip_pdf_extension("acsomega.2c06142") == "acsomega.2c06142"
    assert strip_pdf_extension("acsomega.2c06142.pdf") == "acsomega.2c06142"
    assert strip_pdf_extension("acsomega.2c06142.PDF") == "acsomega.2c06142"
    assert strip_pdf_extension("data/raw/pdf/acsomega.2c06142.pdf") == "acsomega.2c06142"
    assert strip_pdf_extension("10.1021_acs.jmedchem.9b01150") == "10.1021_acs.jmedchem.9b01150"


def test_locate_pdf_with_dotted_doc_id(tmp_path):
    pdf_file = tmp_path / "acsomega.2c06142.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    service = VisualParsingService(pdf_dir=tmp_path)

    found_by_clean = service.locate_pdf("acsomega.2c06142")
    assert found_by_clean == pdf_file.resolve()

    found_by_full = service.locate_pdf("acsomega.2c06142.pdf")
    assert found_by_full == pdf_file.resolve()


def test_locate_pdf_case_insensitive(tmp_path):
    pdf_file = tmp_path / "RJC.2023.1638382.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    service = VisualParsingService(pdf_dir=tmp_path)

    found = service.locate_pdf("rjc.2023.1638382")
    assert found == pdf_file.resolve()


def test_resolve_doc_name_preserves_case_and_dots(tmp_path):
    ingestion_dir = tmp_path / "ingestion"
    (ingestion_dir / "acsomega.2c06142").mkdir(parents=True)
    (ingestion_dir / "RJC.2023.1638382").mkdir(parents=True)

    service = VisualParsingService(ingestion_dir=ingestion_dir)

    assert service._resolve_doc_name("acsomega.2c06142") == "acsomega.2c06142"
    assert service._resolve_doc_name("acsomega.2c06142.pdf") == "acsomega.2c06142"
    assert service._resolve_doc_name("rjc.2023.1638382") == "RJC.2023.1638382"
    assert service._resolve_doc_name("RJC.2023.1638382") == "RJC.2023.1638382"


def test_tool_formatting_includes_partial_notice_and_empty_handling():
    from ae.ingestion.tool import _format_visual_results

    assert _format_visual_results({}) == "No visual results returned."

    partial_out = _format_visual_results(
        {
            "Fig_2": VisualParseRecord(
                visual_id="Fig_2",
                status="partial",
                mode="composite",
                rendered_markdown="| item | val |\n|---|---|\n| A | 1 |",
                parsed_element_ids=["panel_a"],
                unparsed_element_ids=["panel_b"],
            )
        }
    )
    assert '<visual id="Fig_2">' in partial_out
    assert "[Partial parse for Fig_2: unparsed elements remain: panel_b." in partial_out


def test_service_single_visual_failure_preserves_stub_and_marks_failed(
    tmp_path, mock_ingestion_config, monkeypatch
):
    doc_id = "doc_fail_single"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    original_md = (
        "<!-- document_id: doc_fail_single -->\n\n"
        '<visual id="Table_1" type="table">\n'
        "Table 1. Metrics\n"
        "> Important table description\n"
        "</visual>"
    )
    doc_md.write_text(original_md, encoding="utf-8")

    # Pre-seed localization & crop so no PDF/Gemini calls are needed
    from ae.ingestion.parsers.gemini.schemas import PageLocalization, VisualBox

    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Table_1", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    crop_path = artifacts.crops_dir / "Table_1__p1.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"fake_png")
    (artifacts.decompositions_dir).mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Table_1.json",
        VisualDecomposition(mode="single", single_type="table"),
    )

    _seed_valid_stage_meta(artifacts, mock_ingestion_config)
    monkeypatch.setattr(
        "ae.ingestion.service.parse_single_visual",
        lambda *args, **kwargs: TableParseResult(status="failed", content=""),
    )
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()
    # Mock fitz.open so it doesn't need a real PDF
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    results = service.parse_visuals(doc_id, ["Table_1"])
    assert results["Table_1"].status == "failed"
    # Original stub and description on disk must NOT be overwritten with *[Parsing failed]*
    assert doc_md.read_text(encoding="utf-8") == original_md


def test_service_composite_failed_element_remains_unparsed(
    tmp_path, mock_ingestion_config, monkeypatch
):
    doc_id = "doc_fail_elem"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    doc_md.write_text(
        "<!-- document_id: doc_fail_elem -->\n\n"
        '<visual id="Fig_1" type="chart">\nFig 1\n> Panels A and B\n</visual>',
        encoding="utf-8",
    )

    from ae.ingestion.parsers.gemini.schemas import PageLocalization

    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Fig_1", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    crop_path = artifacts.crops_dir / "Fig_1__p1.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"fake_png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Fig_1.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="panel_a" />\n<element id="panel_b" />',
            elements=[
                ElementManifestItem(
                    element_id="panel_a", type="chart", label="A", description="Panel A"
                ),
                ElementManifestItem(
                    element_id="panel_b", type="chart", label="B", description="Panel B"
                ),
            ],
        ),
    )
    artifacts.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Fig_1.json",
        ElementLocalizationResult(boxes=[]),
    )

    _seed_valid_stage_meta(artifacts, mock_ingestion_config)

    def _mock_parse(client, elem_mv, *args, **kwargs):
        if elem_mv.id == "panel_a":
            return ChartParseResult(status="success", content="| x | y |\n|---|---|\n| 1 | 2 |")
        return ChartParseResult(status="failed", content="")

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Fig_1"])
    rec = results["Fig_1"]
    assert rec.status == "partial"
    assert rec.parsed_element_ids == ["panel_a"]
    assert rec.unparsed_element_ids == ["panel_b"]
    assert '<element id="Fig_1/panel_b"' in rec.rendered_markdown


def test_service_populates_mismatch_flagged_smiles_in_summary(
    tmp_path, mock_ingestion_config, monkeypatch
):
    from ae.ingestion.parsers.gemini.schemas import PageLocalization, PipelineSummary

    doc_id = "doc_mismatch_summary"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    doc_md.write_text(
        "<!-- document_id: doc_mismatch_summary -->\n\n"
        "<visual id=\"Scheme_1\" type=\"molecular_structure\">\n"
        "Scheme 1\n"
        "> Single scheme\n"
        "</visual>\n"
        "\n"
        "<visual id=\"Scheme_2\" type=\"molecular_structure\">\n"
        "Scheme 2\n"
        "> Composite scheme\n"
        "</visual>",
        encoding="utf-8",
    )
    artifacts.save_json(
        artifacts.summary_json_path, PipelineSummary(total_placeholders=2, total_manifest_visuals=2)
    )

    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 400, 400]),
                VisualBox(id="Scheme_2", found=True, box_2d=[400, 0, 800, 400]),
            ],
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"fake_png")
    (artifacts.crops_dir / "Scheme_2__p1.png").write_bytes(b"fake_png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_2.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_a" />',
            elements=[
                ElementManifestItem(
                    element_id="mol_a", type="molecular_structure", label="2", description="Comp 2"
                ),
            ],
        ),
    )
    artifacts.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Scheme_2.json",
        ElementLocalizationResult(boxes=[]),
    )

    _seed_valid_stage_meta(artifacts, mock_ingestion_config)

    def _mock_parse(client, mv, *args, **kwargs):
        if mv.id == "Scheme_1":
            return MolecularParseResult(
                entities=[
                    ChemicalEntity(
                        label="1a",
                        smiles="CCO",
                        provenance_status="mismatch_flagged",
                        oracle_notes="Formula mismatch",
                    ),
                    ChemicalEntity(label="1b", smiles="CCC", provenance_status="verified_exact"),
                ]
            )
        return MolecularParseResult(
            entities=[
                ChemicalEntity(
                    label="2",
                    smiles="CCN",
                    provenance_status="mismatch_flagged",
                    oracle_notes="IUPAC mismatch",
                ),
            ]
        )

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    service.parse_visuals(doc_id, ["Scheme_1", "Scheme_2"])
    loaded_sum = PipelineSummary.model_validate(artifacts.load_json(artifacts.summary_json_path))
    assert loaded_sum.mismatch_flagged_smiles == 2

    from ae.core.storage.artifact_status import load_artifact_status_registry

    status_registry = load_artifact_status_registry(artifacts.visual_entity_status_path)
    assert status_registry is not None
    status_by_entity = {entry.entity_id: entry for entry in status_registry.entries}
    assert set(status_by_entity) == {"1a", "2"}
    assert status_by_entity["1a"].mismatch is True
    assert status_by_entity["1a"].code == "verification_mismatch"

    # Re-running against cached visuals must be idempotent (no double counting)
    service.parse_visuals(doc_id, ["Scheme_1", "Scheme_2"])
    loaded_sum2 = PipelineSummary.model_validate(artifacts.load_json(artifacts.summary_json_path))
    assert loaded_sum2.mismatch_flagged_smiles == 2


def test_check_cross_visual_label_consistency_unit():
    from ae.ingestion.parsers.gemini.schemas import AttachmentPoint
    from ae.ingestion.service import check_cross_visual_label_consistency

    # Agreeing Markush scaffolds with different dummy indices [*:1] vs [*:2] -> NO conflict
    e_ok1 = ChemicalEntity(
        label="Cmpd 4-32",
        smiles="c1ccc([*:1])cc1",
        attachment_points=[AttachmentPoint(placeholder="[*:1]", variable="R1")],
    )
    e_ok2 = ChemicalEntity(
        label="4-32",
        smiles="c1ccc([*:2])cc1",
        attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="R1")],
    )
    assert check_cross_visual_label_consistency({"Scheme_1": [e_ok1], "Table_1": [e_ok2]}) == set()
    assert e_ok1.provenance_status == "unverified_valid"
    assert e_ok2.provenance_status == "unverified_valid"

    # Conflicting Markush degree (exocyclic degree==1 vs intraring degree>=2) -> flagged
    e_exo = ChemicalEntity(
        label="Cmpd 4-32",
        smiles="c1ccc([*:2])cc1-c1nc2ccccc2[nH]1",
        attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="R2")],
    )
    e_intra = ChemicalEntity(
        label="4-32",
        smiles="c1cc[*:2]cc1-c1nc2ccccc2[nH]1",
        attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="X")],
    )
    flagged = check_cross_visual_label_consistency({"Scheme_1": [e_exo], "Table_1": [e_intra]})
    assert flagged == {"Scheme_1", "Table_1"}
    assert e_exo.provenance_status == "mismatch_flagged"
    assert e_intra.provenance_status == "mismatch_flagged"
    assert "Table_1" in (e_exo.oracle_notes or "")
    assert "Scheme_1" in (e_intra.oracle_notes or "")


def test_service_cross_visual_consistency_updates_caches_markdown_and_summary(
    tmp_path, mock_ingestion_config, monkeypatch
):
    from ae.ingestion.parsers.gemini.schemas import (
        AttachmentPoint,
        PageLocalization,
        PipelineSummary,
    )

    doc_id = "doc_cross_visual"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    doc_md.write_text(
        "<!-- document_id: doc_cross_visual -->\n\n"
        "<visual id=\"Scheme_1\" type=\"molecular_structure\">\n"
        "Scheme 1\n"
        "> Core scaffold\n"
        "</visual>\n"
        "\n"
        '<visual id="Table_1" type="table">\nTable 1\n> Substituent table\n</visual>',
        encoding="utf-8",
    )
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(total_placeholders=2, total_manifest_visuals=2),
    )

    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 400, 400]),
                VisualBox(id="Table_1", found=True, box_2d=[400, 0, 800, 400]),
            ],
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"fake_png")
    (artifacts.crops_dir / "Table_1__p1.png").write_bytes(b"fake_png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    artifacts.save_json(
        artifacts.decompositions_dir / "Table_1.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_series" />',
            elements=[
                ElementManifestItem(
                    element_id="mol_series",
                    type="molecular_structure",
                    label="4-32",
                    description="Series 4-32",
                )
            ],
        ),
    )
    artifacts.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Table_1.json",
        ElementLocalizationResult(boxes=[]),
    )

    def _mock_parse(client, mv, *args, **kwargs):
        if mv.id == "Scheme_1":
            return MolecularParseResult(
                entities=[
                    ChemicalEntity(
                        label="Cmpd 4-32",
                        smiles="c1ccc([*:2])cc1-c1nc2ccccc2[nH]1",
                        attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="R2")],
                        provenance_status="unverified_valid",
                    )
                ]
            )
        return MolecularParseResult(
            entities=[
                ChemicalEntity(
                    label="4-32",
                    smiles="c1cc[*:2]cc1-c1nc2ccccc2[nH]1",
                    attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="X")],
                    provenance_status="unverified_valid",
                )
            ]
        )

    _seed_valid_stage_meta(artifacts, mock_ingestion_config)
    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    records = service.parse_visuals(doc_id, ["Scheme_1", "Table_1"])
    assert "mismatch_flagged" in records["Scheme_1"].rendered_markdown
    assert "Table_1" in records["Scheme_1"].rendered_markdown
    assert "mismatch_flagged" in records["Table_1"].rendered_markdown
    assert "Scheme_1" in records["Table_1"].rendered_markdown

    # Element JSON cache must be updated with mismatch_flagged + oracle_notes
    elem_saved = MolecularParseResult.model_validate(
        artifacts.load_json(artifacts.parsed_elements_dir / "Table_1__mol_series.json")
    )
    assert elem_saved.entities[0].provenance_status == "mismatch_flagged"
    assert "Scheme_1" in (elem_saved.entities[0].oracle_notes or "")

    # document.md must contain oracle_notes comment for both visuals
    updated_md = artifacts.document_md_path.read_text(encoding="utf-8")
    assert updated_md.count("<!-- oracle_notes:") == 2
    assert "Cross-visual label conflict" in updated_md

    # Summary mismatch_flagged_smiles must reflect both flagged entities
    loaded_sum = PipelineSummary.model_validate(artifacts.load_json(artifacts.summary_json_path))
    assert loaded_sum.mismatch_flagged_smiles == 2


def test_service_enriches_element_context_with_element_callouts(
    tmp_path, mock_ingestion_config, monkeypatch
):
    from ae.ingestion.parsers.gemini.schemas import PageLocalization

    doc_id = "doc_elem_callouts"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    doc_md = artifacts.document_md_path
    doc_md.parent.mkdir(parents=True, exist_ok=True)
    # Put 13-17 early to fill Scheme_1's general callout budget, and 37 far later
    filler_exp = "\n\n".join(
        f"#### 4.5.{i}. 2-(4-chlorophenyl)-1H-benzo[d]imidazole ({i})\n"
        "\n"
        "White solid, yield 70%. HRMS calcd for C13H9ClN2."
        for i in range(13, 25)
    )
    doc_md.write_text(
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Scheme 1. Synthesis of 13-39.\n"
        "> Reaction scheme\n"
        "</visual>\n\n"
        "<!-- page_break -->\n\n"
        "### 2. Biology\n\nAssays.\n\n"
        "<!-- page_break -->\n\n"
        f"{filler_exp}\n\n"
        "#### 4.5.25. (2-(3-(4-fluorophenyl)-1-phenyl-1H-pyrazol-4-yl)-1H-benzo[d]imidazole-1-"
        "yl)(pyridin-4-yl)methanone (37)\n"
        "\n"
        "White powder, yield 76%. ESI-MS: 460.50 (C28H18FN5O, [M+H]+).",
        encoding="utf-8",
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"fake_png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="elem_37_39" />',
            elements=[
                ElementManifestItem(
                    element_id="elem_37_39",
                    type="molecular_structure",
                    label="37-39",
                    description="Series 37-39",
                )
            ],
        ),
    )
    artifacts.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Scheme_1.json",
        ElementLocalizationResult(boxes=[]),
    )

    captured_ctx: list[str] = []

    def _mock_parse(client, mv, crop_list, caption, config, context=""):
        captured_ctx.append(context)
        return MolecularParseResult(entities=[ChemicalEntity(label="37-39", smiles="CCO")])

    _seed_valid_stage_meta(artifacts, mock_ingestion_config)
    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    service = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    service.parse_visuals(doc_id, ["Scheme_1"])
    assert len(captured_ctx) == 1
    assert "pyridin-4-yl" in captured_ctx[0]
    assert "C28H18FN5O" in captured_ctx[0]


def test_cross_visual_consistency_normalizes_spaced_hyphens():
    from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
    from ae.ingestion.service import (
        _normalize_consistency_label,
        check_cross_visual_label_consistency,
    )

    assert _normalize_consistency_label("Cmpd 4-32") == "4-32"
    assert _normalize_consistency_label("Cmpd 4- 32") == "4-32"
    assert _normalize_consistency_label("Cmpd 33 - 44") == "33-44"

    e_scheme = ChemicalEntity(
        label="Cmpd 4-32",
        smiles="O=C(Nc1ccc(-c2nc3cc([*:1])cc([*:2])c3[nH]2)cc1)[*:3]C(=O)[*:4]",
    )
    e_table = ChemicalEntity(
        label="Cmpd 4- 32",
        smiles="O=C(Nc1ccc(-c2nc3cc([*:1])c[*:2]c3[nH]2)cc1)[*:3]C(=O)[*:4]",
    )

    flagged = check_cross_visual_label_consistency(
        {"Scheme_1": [e_scheme], "Table_1": [e_table]}
    )
    assert flagged == {"Scheme_1", "Table_1"}
    assert e_scheme.provenance_status == "mismatch_flagged"
    assert e_table.provenance_status == "mismatch_flagged"


def test_bug063_mismatch_reload_handles_parens_colons_and_composite_element_order(
    tmp_path: Path, mock_ingestion_config, monkeypatch
):
    (
        "Cached reload counts mismatch_flagged for (R)-1a / 2a (trans) / 3a:b and aggregates "
        "composite elements deterministically."
    )
    from ae.ingestion.parsers.gemini.schemas import PageLocalization, PipelineSummary

    doc_id = "doc_mm_reload"
    artifacts = ArtifactManager(doc_id, base_dir=mock_ingestion_config.ingestion_dir)
    artifacts.document_md_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.document_md_path.write_text(
        "<!-- document_id: doc_mm_reload -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\nS1\n</visual>\n\n'
        '<visual id="Scheme_2" type="molecular_structure">\nS2\n</visual>\n\n'
        '<visual id="Scheme_3" type="molecular_structure">\nS3\n</visual>',
        encoding="utf-8",
    )
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(total_placeholders=3, total_manifest_visuals=3),
    )

    # Pre-seed Scheme_1 (cached single visual with parens/colons in labels inside oracle_notes, no
    # mismatch_flagged_count field)
    artifacts.parsed_visuals_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.parsed_visuals_dir / "Scheme_1.json",
        {
            "visual_id": "Scheme_1",
            "status": "success",
            "mode": "single",
            "rendered_markdown": (
                "| Label | SMILES |\n| :--- | :--- |\n| **(R)-1a** | `CCO` |\n"
                "<!-- oracle_notes: (R)-1a: mismatch_flagged (Formula mismatch); "
                "2a (trans): mismatch_flagged (IUPAC mismatch); "
                "3a:b: mismatch_flagged (Conflict) -->"
            ),
        },
    )

    # Pre-seed Scheme_2 (cached composite with two element files sharing (label, smiles), one
    # verified and one mismatch_flagged)
    artifacts.save_json(
        artifacts.parsed_visuals_dir / "Scheme_2.json",
        VisualParseRecord(
            visual_id="Scheme_2",
            status="success",
            mode="composite",
            parsed_element_ids=["a_first", "b_second"],
            rendered_markdown="| **4a** | `CCC` |",
        ),
    )
    artifacts.parsed_elements_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.parsed_elements_dir / "Scheme_2__a_first.json",
        MolecularParseResult(
            entities=[ChemicalEntity(label="4a", smiles="CCC", provenance_status="verified_exact")]
        ),
    )
    artifacts.save_json(
        artifacts.parsed_elements_dir / "Scheme_2__b_second.json",
        MolecularParseResult(
            entities=[
                ChemicalEntity(label="4a", smiles="CCC", provenance_status="mismatch_flagged")
            ]
        ),
    )

    # Parse Scheme_3 fresh (with 0 mismatches) to trigger summary recalculation across all 3
    # cached/new visuals
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_3", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_3__p1.png").write_bytes(b"png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_3.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    _seed_valid_stage_meta(artifacts, mock_ingestion_config)
    monkeypatch.setattr(
        "ae.ingestion.service.parse_single_visual",
        lambda *_a, **_kw: MolecularParseResult(
            entities=[ChemicalEntity(label="5a", smiles="CCN", provenance_status="verified_exact")]
        ),
    )
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4")
    import pymupdf as fitz

    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *_a, **_kw: mock_doc)

    svc = VisualParsingService(
        config=mock_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=mock_ingestion_config.ingestion_dir,
    )
    svc._client = MagicMock()
    svc.parse_visuals(doc_id, ["Scheme_3"])

    loaded = PipelineSummary.model_validate(artifacts.load_json(artifacts.summary_json_path))
    # 3 from Scheme_1 + 1 from Scheme_2 (any mismatch across a_first/b_second) + 0 from Scheme_3 = 4
    assert loaded.mismatch_flagged_smiles == 4








def test_coordination_prompt_rules_are_profile_gated() -> None:
    vis = ManifestVisual(
        id="Figure_1",
        type="molecular_structure",
        description="Coordination complexes",
        panel_label="A",
    )
    organic_prompt, _ = compose_parse_prompt(
        vis,
        caption="Complexes",
        crops_count=1,
        visual_domain_profile="organic_molecules",
    )
    coordination_prompt, _ = compose_parse_prompt(
        vis,
        caption="Complexes",
        crops_count=1,
        visual_domain_profile="coordination_complexes",
    )
    rule = "Do not encode dashed hydrogen bonds"
    assert rule not in organic_prompt
    assert rule in coordination_prompt
    assert "never duplicate `[M]` in branches" in coordination_prompt


def test_silent_guard_detects_truncated_smiles_and_missing_panels() -> None:
    truncated_result = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label="A", smiles="CCO"),
            ChemicalEntity(label="B", smiles="CCN"),
            ChemicalEntity(label="C", smiles="COCCCP(C)->[Tc+]1???"),
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            truncated_result,
            "molecular_structure",
            description="Coordination complexes A–E with ligands",
        )
        == "truncated_molecular_smiles"
    )

    incomplete_result = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label="A", smiles="CCO"),
            ChemicalEntity(label="B", smiles="CCN"),
            ChemicalEntity(label="C", smiles="CCC"),
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            incomplete_result,
            "molecular_structure",
            description="Coordination complexes A–E with ligands",
        )
        == "incomplete_molecular_panels"
    )

    complete_result = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label=label, smiles="CCO") for label in ("A", "B", "C", "D", "E")
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            complete_result,
            "molecular_structure",
            description="Coordination complexes A–E with ligands",
        )
        is None
    )

    markush_series = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="2a", smiles="CCO")],
    )
    assert (
        detect_visual_parse_silent_error(
            markush_series,
            "molecular_structure",
            description="Markush series 2a–2l",
        )
        is None
    )


def test_silent_guard_retry_does_not_replace_with_fewer_valid_entities(
    mock_ingestion_config,
) -> None:
    cfg = mock_ingestion_config
    cfg.stages.parse_visuals.molecule.validation.validate_rdkit = False
    cfg.execution.silent_error_guard = True
    original = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label="A", smiles="CCO"),
            ChemicalEntity(label="B", smiles="CCN"),
            ChemicalEntity(label="C", smiles="CCO???"),
        ],
    )
    retry = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO")],
    )
    client = MagicMock()
    client.generate_structured.side_effect = [original, retry]
    visual = ManifestVisual(
        id="Figure_3",
        type="molecular_structure",
        pages=[1],
        description="Coordination complexes A–E",
    )

    result = parse_single_visual(client, visual, [], "Complexes A–E", cfg)

    assert client.generate_structured.call_count == 2
    assert result is original
    assert len(result.entities) == 3


def test_fail_stub_mixed_table_profile_persists_table_schema(
    tmp_path: Path, mock_ingestion_config, monkeypatch
) -> None:
    artifacts = ArtifactManager(tmp_path, "doc_mixed_table_fail")
    visual = ManifestVisual(
        id="Mixed_1",
        type="mixed",
        pages=[1],
        description="Mixed table and chart",
    )
    manifest = Manifest(doc_id="doc_mixed_table_fail", total_pages=1, visuals=[visual])
    crop = tmp_path / "Mixed_1.png"
    crop.write_bytes(b"PNG")
    profile = VisualDomainProfileConfig(name="table_domain", default_visual_type="table")
    calls: list[None] = []

    def _always_fail(*args, **kwargs):
        calls.append(None)
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.parse_visuals.parse_single_visual",
        _always_fail,
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.parse_visuals.time.sleep", lambda _: None
    )

    results = run_parse_visuals(
        MagicMock(),
        manifest,
        {"Mixed_1": [crop]},
        artifacts,
        mock_ingestion_config,
        visual_domain_profile=profile,
    )

    assert len(calls) == 2
    result = results["Mixed_1"]
    assert isinstance(result, TableParseResult)
    assert result.status == "failed"
    assert result.content == ""

    saved = artifacts.load_json(artifacts.parsed_visuals_dir / "Mixed_1.json")
    assert saved["status"] == "failed"
    assert saved["content"] == ""
    _, schema_cls = compose_parse_prompt(
        visual,
        "",
        1,
        visual_domain_profile=profile,
        config=mock_ingestion_config,
    )
    assert schema_cls is TableParseResult
    revalidated = schema_cls.model_validate(saved)
    assert isinstance(revalidated, TableParseResult)
    assert revalidated.content == ""


def test_fail_stub_mixed_non_table_profile_returns_chart_schema(
    tmp_path: Path, mock_ingestion_config, monkeypatch
) -> None:
    artifacts = ArtifactManager(tmp_path, "doc_mixed_chart_fail")
    visual = ManifestVisual(
        id="Mixed_2",
        type="mixed",
        pages=[1],
        description="Mixed chart visual",
    )
    manifest = Manifest(doc_id="doc_mixed_chart_fail", total_pages=1, visuals=[visual])
    crop = tmp_path / "Mixed_2.png"
    crop.write_bytes(b"PNG")
    profile = VisualDomainProfileConfig(name="chart_domain", default_visual_type="chart")

    def _always_fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.parse_visuals.parse_single_visual",
        _always_fail,
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.parse_visuals.time.sleep", lambda _: None
    )

    results = run_parse_visuals(
        MagicMock(),
        manifest,
        {"Mixed_2": [crop]},
        artifacts,
        mock_ingestion_config,
        visual_domain_profile=profile,
    )

    result = results["Mixed_2"]
    assert isinstance(result, ChartParseResult)
    assert result.status == "failed"

    saved = artifacts.load_json(artifacts.parsed_visuals_dir / "Mixed_2.json")
    _, schema_cls = compose_parse_prompt(
        visual,
        "",
        1,
        visual_domain_profile=profile,
        config=mock_ingestion_config,
    )
    assert schema_cls is ChartParseResult
    assert schema_cls.model_validate(saved).status == "failed"
