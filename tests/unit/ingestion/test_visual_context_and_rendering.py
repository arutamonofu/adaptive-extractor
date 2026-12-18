(
    "Unit tests for local/template context extraction, HTML composite tables, and Markush "
    "attachment bindings."
)

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pymupdf as fitz

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    AttachmentPoint,
    ChemicalEntity,
    ElementLocalizationResult,
    ElementManifestItem,
    MolecularParseResult,
    PageLocalization,
    VisualBox,
    VisualDecomposition,
)
from ae.ingestion.parsers.gemini.stages.context import (
    extract_element_callout_context,
    extract_element_template_context,
    extract_local_text_context,
)
from ae.ingestion.parsers.gemini.stages.rdkit_validation import validate_and_canonicalize
from ae.ingestion.parsers.gemini.stages.render_markdown import (
    extract_unparsed_visual_ids,
    render_composite_block,
    render_parse_body,
)
from ae.ingestion.service import VisualParsingService


def test_extract_local_text_context_collapses_neighbor_visuals_and_finds_cross_refs():
    huge_registry = "\n".join(f"| **97a_{i}** | `c1ccccc1` |" for i in range(60))
    filler = ("Unrelated background discussion paragraph. " * 15).strip()
    doc_md = (
        "<!-- document_id: test_paper -->\n\n"
        "### 1. Introduction\n\n"
        "Early studies on Table 11 showed promising MIC values for 3-pyridine derivatives.\n\n"
        f"{filler}\n\n"
        f"{filler}\n\n"
        f"{filler}\n\n"
        "### 2.3. Benzimidazoles\n\n"
        "Compound 98a, with a 3-pyridine moiety at C5, showed MIC = 0.25 µg/mL. "
        "Introduction of F at C6 on 98b kept potency.\n\n"
        '<visual id="Scheme_27" type="molecular_structure">\n'
        "Scheme 27. Synthesis of benzimidazole-pyrazoles 98a-98i.\n\n"
        f"{huge_registry}\n"
        "</visual>\n\n"
        "<!-- page_break -->\n\n"
        '<visual id="Table_11" type="table">\n'
        "Table 11. MIC values and SAR studies.\n"
        "> Table stub\n"
        "</visual>\n\n"
        "Next section discusses indoline derivatives 35."
    )

    ctx = extract_local_text_context(doc_md, "Table_11")

    assert "Compound 98a, with a 3-pyridine moiety at C5" in ctx
    assert "[Visual Scheme_27: Scheme 27. Synthesis of benzimidazole-pyrazoles 98a-98i.]" in ctx
    assert "97a_50" not in ctx
    assert "Next section discusses indoline derivatives 35." in ctx
    assert "Cross-referenced paragraphs:" in ctx
    assert "Early studies on Table 11 showed promising MIC values" in ctx


def test_extract_local_text_context_skips_unlabeled_cross_refs():
    doc_md = (
        "Some introductory text.\n\n"
        '<visual id="Unlabeled_p2_1" type="molecular_structure">\n'
        "> Unlabeled structure\n"
        "</visual>\n\n"
        "Following text."
    )
    ctx = extract_local_text_context(doc_md, "Unlabeled_p2_1")
    assert "Some introductory text." in ctx
    assert "Following text." in ctx
    assert "Cross-referenced paragraphs:" not in ctx


def test_extract_local_text_context_strips_omitted_comments():
    doc_md = (
        "<!-- document_id: doc_omitted -->\n\n"
        "<!-- omitted -->\n\n"
        "<!-- page_break -->\n\n"
        "Real prose before visual.\n\n"
        '<visual id="Table_1" type="table">\n'
        "Table 1. MIC data.\n"
        "> MIC values\n"
        "</visual>\n\n"
        "<!-- omitted -->\n\n"
        "<!-- page_break -->\n\n"
        "<!-- omitted -->\n\n"
        "Real prose after visual."
    )
    ctx = extract_local_text_context(doc_md, "Table_1")
    assert "<!-- omitted -->" not in ctx
    assert "Real prose before visual." in ctx
    assert "Real prose after visual." in ctx


def test_extract_element_template_context_html_and_pipe_tables():
    html_table = (
        "<table>\n"
        "  <thead>\n"
        '    <tr><th rowspan="2">Compounds</th><th colspan="2">Substituents</th>'
        '<th colspan="2">Minimum Inhibitory Concentration µg/mL</th></tr>\n'
        "    <tr><th>C5</th><th>C6</th><th>Sa</th><th>Sa + HS</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr><td>98a</td><td><element id=\"mol_98a\" "
        "/></td><td>H</td><td>0.25</td><td>4</td></tr>\n"
        "    <tr><td>98b</td><td><element id=\"mol_98b\" "
        "/></td><td>F</td><td>0.25</td><td>2</td></tr>\n"
        "  </tbody>\n"
        "</table>"
    )
    ctx_b = extract_element_template_context(html_table, "mol_98b")
    assert "Minimum Inhibitory Concentration µg/mL" in ctx_b
    assert "<th>C5</th>" in ctx_b
    assert '<element id="mol_98b" />' in ctx_b
    assert "mol_98a" not in ctx_b

    pipe_table = (
        "| Compounds | C5 | C6 |\n"
        "| :--- | :--- | :--- |\n"
        '| 98a | <element id="mol_98a" /> | H |\n'
        '| 98b | <element id="mol_98b" /> | F |'
    )
    pipe_ctx = extract_element_template_context(pipe_table, "mol_98b")
    assert "| Compounds | C5 | C6 |" in pipe_ctx
    assert '<element id="mol_98b" />' in pipe_ctx
    assert "mol_98a" not in pipe_ctx


def test_attachment_points_schema_rdkit_and_rendering():
    schema = MolecularParseResult.model_json_schema()
    entity_props = schema["$defs"]["ChemicalEntity"]["properties"]
    assert "attachment_points" in entity_props
    # Ensure no dict / additionalProperties in generated Gemini schema
    assert "additionalProperties" not in str(schema)

    # RDKit canonicalization preserves [*:1] and [*:2]
    valid, canonical, err = validate_and_canonicalize("[*:1]c1ccc([*:2])cc1")
    assert valid is True
    assert err is None
    assert "[*:1]" in canonical
    assert "[*:2]" in canonical

    # Composite rendering includes Attachment Points column when present
    decomp = VisualDecomposition(
        mode="composite",
        composition_template='<element id="mol_98" />',
        elements=[
            ElementManifestItem(
                element_id="mol_98",
                type="molecular_structure",
                label="98a-98i",
                description="Core scaffold",
            )
        ],
    )
    mol_res = MolecularParseResult(
        entities=[
            ChemicalEntity(
                label="98a-98i",
                smiles="c1cc([*:1])cnn1",
                attachment_points=[
                    AttachmentPoint(placeholder="[*:1]", variable="R (C7)"),
                ],
            )
        ]
    )
    rendered_comp = render_composite_block(decomp, {"mol_98": mol_res}, visual_id="Scheme_27")
    assert "| Label | SMILES | Attachment Points |" in rendered_comp
    assert "| **98a-98i** | `c1cc([*:1])cnn1` | `[*:1]` = R (C7) |" in rendered_comp

    rendered_single = render_parse_body(mol_res)
    assert "| Label | SMILES | Attachment Points |" in rendered_single
    assert "`[*:1]` = R (C7)" in rendered_single


def test_extract_unparsed_visual_ids_handles_html_tables():
    doc = (
        '<visual id="Table_11" type="table">\n'
        "Table 11. MIC values.\n\n"
        '<table><tr><th>MIC µg/mL</th></tr><tr><td><element id="Table_11/mol_98a" label="98a" '
        'type="molecular_structure">[Unparsed: C5 substituent]</element></td></tr></table>\n'
        "</visual>\n\n"
        '<visual id="Table_12" type="table">\n'
        "Table 12. Complete HTML table.\n\n"
        "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>\n"
        "</visual>"
    )
    unparsed = extract_unparsed_visual_ids(doc)
    assert unparsed == ["Table_11/mol_98a"]


def test_service_passes_local_and_template_context(tmp_path: Path, monkeypatch):
    cfg = IngestionConfig(
        provider="gemini",
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "ctx_doc"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)
    artifacts.document_md_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.document_md_path.write_text(
        "<!-- document_id: ctx_doc -->\n\n"
        "### 2.2. Indoline Derivatives\n\n"
        "Reaction of propargyl benzimidazole 33 with 2-azido-1-(indolin-1-yl)ethanone 34 gave 35.\n"
        "\n"
        '<visual id="Scheme_8" type="molecular_structure">\n'
        "Scheme 8. Synthesis of 35a-35g.\n"
        "> Synthesis scheme\n"
        "</visual>",
        encoding="utf-8",
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_8", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    crop_path = artifacts.crops_dir / "Scheme_8__p1.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"fake_png")

    captured: dict[str, str] = {}

    def _mock_decompose(
        client,
        visual_id,
        visual_crops,
        caption,
        visual_type,
        arts,
        config,
        description="",
        local_context="",
    ):
        captured["decompose_local_context"] = local_context
        return VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_35" />\n35a: R1 = H',
            elements=[
                ElementManifestItem(
                    element_id="mol_35",
                    type="molecular_structure",
                    label="35a",
                    description="Product scaffold 35a on right",
                )
            ],
        )

    def _mock_parse_single(client, elem_mv, crop_list, caption, config, context=""):
        captured["parse_element_context"] = context
        return MolecularParseResult(
            entities=[ChemicalEntity(label="35a", smiles="O=C(Cn1ccnn1)N1CCc2ccccc21")]
        )

    monkeypatch.setattr("ae.ingestion.service.decompose_visual", _mock_decompose)
    monkeypatch.setattr(
        "ae.ingestion.service.localize_elements",
        lambda *args, **kwargs: ElementLocalizationResult(boxes=[]),
    )
    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse_single)

    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *args, **kwargs: mock_doc)

    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint("segment_and_crop_visuals_elements", cfg),
    )
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals", cfg, parse_visuals_subdir=artifacts.parse_dir.name
        ),
    )
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Scheme_8"])
    assert results["Scheme_8"].status == "success"
    assert "indolin-1-yl" in captured["decompose_local_context"]
    assert "Element Placement in Visual:" in captured["parse_element_context"]
    assert "35a: R1 = H" in captured["parse_element_context"]
    assert "Surrounding Article Context:" in captured["parse_element_context"]
    assert "indolin-1-yl" in captured["parse_element_context"]


def test_context_alphanumeric_ranges_two_tier_sorting_and_element_callouts():
    # Abstract/Results filler (Tier 2: mentions carbonyl/yield without HRMS/Formula/IUPAC)
    results_para = (
        "Results: Compounds 13-39 containing a carbonyl group were obtained in moderate yield "
        "(55%)."
    )
    # Experimental headings + HRMS (Tier 1) far later in the document for 37, 38, and 5a-5d
    exp_13 = (
        "#### 4.5.1. 2-(3-(phenyl)-1-phenyl-1H-pyrazol-4-yl)-1H-benzo[d]imidazole (13)\n\n"
        "White solid, yield 70%. HRMS calcd for C22H16N4."
    )
    exp_37 = (
        "#### 4.5.25. (2-(3-(4-fluorophenyl)-1-phenyl-1H-pyrazol-4-yl)-1H-benzo[d]imidazole-1-"
        "yl)(pyridin-4-yl)methanone (37)\n"
        "\n"
        "White powder, yield 76%. ESI-MS: 460.50 (C28H18FN5O, [M+H]+)."
    )
    exp_5b = (
        "#### 4.6.2. 5-fluoro-2-(4-chlorophenyl)-1H-benzo[d]imidazole (5b)\n\n"
        "Yellow solid, yield 68%. Anal. Calcd for C13H8ClFN2."
    )
    doc_md = "\n\n".join(
        [
            "### 1. Abstract",
            results_para,
            "<!-- page_break -->",
            "### 1.5. Background",
            "General overview.",
            "<!-- page_break -->",
            "<visual id=\"Scheme_1\" type=\"molecular_structure\">\n"
            "Scheme 1. Synthesis of 13-39 and 5a-5d.\n"
            "</visual>",
            "<!-- page_break -->",
            "### 2. Discussion",
            "Further commentary.",
            "<!-- page_break -->",
            "### 4. Experimental",
            exp_13,
            exp_5b,
            exp_37,
        ]
    )

    # Tier 1 Experimental callouts outrank Tier 2 Results callout even under tight max_callout_chars
    ctx_tight = extract_local_text_context(
        doc_md,
        "Scheme_1",
        caption_map={"Scheme_1": "Scheme 1. Synthesis of 13-39 and 5a-5d."},
        max_callout_chars=300,
    )
    assert "In-text callouts:" in ctx_tight
    assert "C22H16N4" in ctx_tight
    assert "C13H8ClFN2" in ctx_tight
    assert "Results: Compounds 13-39" not in ctx_tight
    assert "C28H18FN5O" not in ctx_tight

    # Element-focused callout retrieval finds 37-39 specifically even when excluded from Scheme_1
    # general budget
    elem_ctx = extract_element_callout_context(
        doc_md,
        "37-39",
        exclude_text=ctx_tight,
        max_callout_chars=500,
    )
    assert "In-text callouts:" in elem_ctx
    assert "pyridin-4-yl" in elem_ctx
    assert "C28H18FN5O" in elem_ctx
    assert "C22H16N4" not in elem_ctx


def test_attachment_type_ring_variable_schema_and_rendering():
    schema = MolecularParseResult.model_json_schema()
    ap_props = schema["$defs"]["AttachmentPoint"]["properties"]
    assert "attachment_type" in ap_props
    assert "additionalProperties" not in str(schema)

    mol_res = MolecularParseResult(
        entities=[
            ChemicalEntity(
                label="13-27",
                smiles="c1cc([*:2])ccc1",
                attachment_points=[
                    AttachmentPoint(
                        placeholder="[*:2]",
                        variable="R2",
                        attachment_type="ring_variable",
                    ),
                    AttachmentPoint(
                        placeholder="[*:3]",
                        variable="R3 (variable ring position)",
                        attachment_type="ring_variable",
                    ),
                ],
            )
        ]
    )
    rendered = render_parse_body(mol_res)
    assert "`[*:2]` = R2 (variable ring position)" in rendered
    assert "`[*:3]` = R3 (variable ring position)" in rendered
    assert "(variable ring position) (variable ring position)" not in rendered


def test_bug057_select_callout_paragraphs_priority_budget_and_dedup():
    from ae.ingestion.parsers.gemini.stages.context import _select_callout_paragraphs

    para_3 = "Compound 3 exhibited strong activity; HRMS calcd for C15H14N2O: 238.1106."
    para_99 = "Compound 99 exhibited moderate activity; HRMS calcd for C16H16N2O: 252.1263."
    para_long = "Compound 99 NMR spectrum: " + ("CH2 multiplet signal. " * 100)

    # priority_tokens=['3'] must match even when not in compound_tokens, and dedup identical paras
    picked = _select_callout_paragraphs(
        [para_99, para_3, para_3, para_long],
        ["99"],
        max_callout_chars=500,
        priority_tokens=["3"],
    )
    assert picked[0] == para_3
    assert picked.count(para_3) == 1
    assert sum(len(p) for p in picked) <= 500

    # max_callout_chars <= 0 must return empty list
    assert _select_callout_paragraphs([para_3], ["3"], max_callout_chars=0) == []
    assert _select_callout_paragraphs([para_3], ["3"], max_callout_chars=-10) == []


def test_in_text_callouts_filter_other_visual_references_on_abram2006() -> None:
    from ae.ingestion.parsers.gemini.stages.context import _build_visual_mention_pattern

    root = Path(__file__).resolve().parents[3]
    doc_path = (
        root
        / "data"
        / "interim"
        / "ab_decompose_test"
        / "scratch_cache"
        / "abram2006"
        / "02_manifest_visuals"
        / "manifest_enriched_text.md"
    )
    if doc_path.exists():
        doc_md = doc_path.read_text(encoding="utf-8")
    else:
        # Minimal equivalent excerpt if ignored interim data is unavailable.
        doc_md = (
            "Complexes of $^{99\\text{m}}\\text{Tc}$ with phosphonate ligands are widely used. "
            "One example, methylenediphosphonate (MDP), is shown in Figure 1, but also "
            "derivatives such as HMDP are in routine use.\n\n"
            "The resulting $^{99\\text{m}}$Tc-MIBI complex (Figure 3A) can be synthesized. "
            "The myocardial uptake of [$^{99\\text{m}}$Tc(MIBI)$_{6}$]$^{+}$ is high.\n\n"
            '<visual id="Figure_3">\nFigure 3. Heart-seeking complexes.\n</visual>'
        )

    caption = "Figure 3. Heart-seeking $^{99\\text{m}}$Tc complexes."
    description = (
        "2D structures of heart-seeking 99mTc complexes A–E, including cationic "
        "[99mTc(MIBI)6]+, phosphine (A), isocyanide (B), dioxotetradentate (C) and "
        "chlorochelate (D) frameworks."
    )
    ctx = extract_local_text_context(
        doc_md,
        "Figure_3",
        caption_map={"Figure_3": caption},
        description=description,
    )
    callout_body = ctx.split("In-text callouts:\n", 1)[1] if "In-text callouts:" in ctx else ""
    assert "methylenediphosphonate (MDP)" not in callout_body
    assert "shown in Figure 1" not in callout_body

    pattern = _build_visual_mention_pattern("Figure_3")
    assert pattern is not None
    assert pattern.search("Figure 3") is not None
    assert pattern.search("Fig. 3") is not None
    assert pattern.search("Figure 3A–E") is not None
    assert pattern.search("Figure 3D") is not None
    assert pattern.search("Figure 1") is None
    assert pattern.search("Figure 30") is None
    assert pattern.search("3") is None


def test_references_other_visual_ignores_table_but_rejects_foreign_figure() -> None:
    from ae.ingestion.parsers.gemini.stages.context import (
        _build_visual_mention_pattern,
        _references_other_visual,
    )

    pattern = _build_visual_mention_pattern("Figure_3")
    table_para = (
        "HRMS (ESI) calcd for C12H10O2 [M+H]+ 187.0754, found 187.0758 "
        "for Compound 3a; see Table 1."
    )
    figure_para = (
        "HRMS (ESI) calcd for C13H11NO2 [M+H]+ 214.0868, found 214.0872 "
        "for Compound 3a; see Figure 1."
    )

    assert _references_other_visual(table_para, pattern) is False
    assert _references_other_visual(figure_para, pattern) is True


def test_element_callout_context_visual_id_filter_and_table_modality() -> None:
    table_para = (
        "HRMS (ESI) calcd for C12H10O2 [M+H]+ 187.0754, found 187.0758 "
        "for Compound 3a; see Table 1."
    )
    figure_para = (
        "HRMS (ESI) calcd for C13H11NO2 [M+H]+ 214.0868, found 214.0872 "
        "for Compound 3a; see Figure 1."
    )
    doc_md = "\n\n".join(
        [
            "## Experimental Section",
            table_para,
            figure_para,
            '<visual id="Figure_3">\nCompound 3a\n</visual>',
        ]
    )

    filtered = extract_element_callout_context(doc_md, "3a", visual_id="Figure_3")
    assert "In-text callouts:" in filtered
    assert "C12H10O2" in filtered
    assert "Table 1" in filtered
    assert "C13H11NO2" not in filtered
    assert "Figure 1" not in filtered

    unfiltered = extract_element_callout_context(doc_md, "3a")
    assert "C12H10O2" in unfiltered
    assert "C13H11NO2" in unfiltered


def test_local_text_context_keeps_table_reference_in_callouts() -> None:
    table_para = (
        "HRMS (ESI) calcd for C12H10O2 [M+H]+ 187.0754, found 187.0758 "
        "for Compound 3a; see Table 1."
    )
    figure_para = (
        "HRMS (ESI) calcd for C13H11NO2 [M+H]+ 214.0868, found 214.0872 "
        "for Compound 3a; see Figure 1."
    )
    doc_md = "\n\n".join(
        [
            "## Experimental Section",
            table_para,
            figure_para,
            '<visual id="Figure_3">\nCompound 3a\n</visual>',
        ]
    )

    ctx = extract_local_text_context(
        doc_md,
        "Figure_3",
        caption_map={"Figure_3": "Compound 3a"},
        max_before_chars=0,
        max_after_chars=0,
        max_ref_chars=0,
    )
    callout_body = ctx.split("In-text callouts:\n", 1)[1] if "In-text callouts:" in ctx else ""
    assert "C12H10O2" in callout_body
    assert "Table 1" in callout_body
    assert "C13H11NO2" not in callout_body


def test_callout_heading_not_merged_with_paragraph_separated_by_foreign_visual_ref() -> None:
    heading = "### 4.2. Complex 3C"
    foreign_ref = "See Figure 2 for the synthesis of the related complex."
    characterisation = "Yield 85%, HRMS calcd for C10H10O2: 162.0681, found 162.0685."
    visual = '<visual id="Figure_3">\nFigure 3. Complex 3C.\n</visual>'

    doc_md = "\n\n".join([visual, heading, foreign_ref, characterisation])

    local_ctx = extract_local_text_context(
        doc_md,
        "Figure_3",
        caption_map={"Figure_3": "Complex 3C"},
        max_before_chars=0,
        max_after_chars=0,
        max_ref_chars=0,
    )
    element_ctx = extract_element_callout_context(doc_md, "3C", visual_id="Figure_3")

    glued = f"{heading}\n{characterisation}"
    for ctx in (local_ctx, element_ctx):
        assert glued not in ctx
        assert foreign_ref not in ctx

    adjacent_doc_md = "\n\n".join([visual, heading, characterisation])
    adjacent_local_ctx = extract_local_text_context(
        adjacent_doc_md,
        "Figure_3",
        caption_map={"Figure_3": "Complex 3C"},
        max_before_chars=0,
        max_after_chars=0,
        max_ref_chars=0,
    )
    adjacent_element_ctx = extract_element_callout_context(
        adjacent_doc_md,
        "3C",
        visual_id="Figure_3",
    )

    for ctx in (adjacent_local_ctx, adjacent_element_ctx):
        assert glued in ctx

