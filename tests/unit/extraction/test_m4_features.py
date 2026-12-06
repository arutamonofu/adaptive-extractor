"""Targeted unit tests for Milestone M4 extraction features (F5, F14, F17-F22, F25, F26)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import dspy
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from ae.core.config.settings import Settings
from ae.core.llm.history_logger import extraction_log_context, update_extraction_log_context
from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.core.schema.domain_tools.chemistry import is_markush_applicable
from ae.extraction.agent import UniversalExtractor
from ae.extraction.cli import _resolve_extraction_history_dir, add_dataset_arguments
from ae.extraction.graph import (
    ExtractionGraph,
    _is_truncation_error,
    _normalize_scalar_for_dedup,
    _record_dedup_key,
)
from ae.extraction.sanity import StructuredOutputSanityError


class _ChemRec(BaseModel):
    compound_id: str = Field(...)
    smiles: str = Field(default="C", description="VERBOSE_CHEM_DESC_SMILES")
    ic50_val: str | None = Field(default=None, description="VERBOSE_CHEM_DESC_IC50")
    ic50_unit: str | None = Field(default=None)
    notes: str | None = Field(default=None, description="VERBOSE_CHEM_DESC_NOTES")


class _ChemOut(BaseModel):
    records: list[_ChemRec] = Field(default_factory=list)


class _DummySig(dspy.Signature):
    """Extract compounds."""

    document_text: str = dspy.InputField()
    extracted_data: _ChemOut = dspy.OutputField()


def test_f5_cli_dataset_args_and_history_dir_fallback(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser)
    args = parser.parse_args(["--dataset", "ds_alpha", "--dataset-root", str(tmp_path / "ds_root")])
    assert args.dataset == "ds_alpha"
    assert args.dataset_root == str(tmp_path / "ds_root")

    mock_settings = SimpleNamespace(
        extraction=SimpleNamespace(execution=SimpleNamespace(history_dir=None)),
        paths=SimpleNamespace(extracted_dir=tmp_path / "data" / "processed" / "extracted"),
    )
    resolved = _resolve_extraction_history_dir(mock_settings)
    assert resolved == tmp_path / "data" / "processed" / "logs" / "llm" / "extraction"


def test_f5_and_f14_universal_extractor_preserves_dataset_and_schema_config(
    tmp_path: Path, monkeypatch
) -> None:
    ds_root = tmp_path / "datasets"
    ds_ing = ds_root / "chem_ds" / "interim" / "ingestion"
    ds_pdf = ds_root / "chem_ds" / "raw" / "pdfs"
    ds_ing.mkdir(parents=True)
    ds_pdf.mkdir(parents=True)

    schema_cfg = SchemaConfig(
        name="chem_f14",
        fields={
            "compound_id": FieldSpec(type=str, required=True),
            "smiles": FieldSpec(type=str, required=False),
            "ic50_val": FieldSpec(type=str, required=False),
            "ic50_unit": FieldSpec(type=str, required=False),
        },
        compare_fields=["compound_id", "smiles"],
        dedup_key_fields=["compound_id"],
        unit_pairs=[("ic50_val", "ic50_unit")],
    )

    loaded_calls: list[dict] = []
    real_load = Settings.load

    def _spy_load(*args, **kwargs):
        loaded_calls.append(dict(kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(Settings, "load", staticmethod(_spy_load))

    mock_chat = MagicMock()
    extractor = UniversalExtractor(
        _DummySig,
        chat_model=mock_chat,
        ingestion_dir=ds_ing,
        pdf_dir=ds_pdf,
        dataset="chem_ds",
        dataset_root=ds_root,
        schema_config=schema_cfg,
    )
    graph = extractor._get_or_create_graph()
    assert graph is not None
    assert graph.ingestion_dir == ds_ing
    assert graph.pdf_dir == ds_pdf
    assert graph.dataset == "chem_ds"
    assert graph.dataset_root == ds_root
    assert graph.dedup_key_fields == ["compound_id"]
    assert graph.unit_pairs == [("ic50_val", "ic50_unit")]
    assert any(
        c.get("dataset") == "chem_ds" and c.get("dataset_root") == ds_root for c in loaded_calls
    )


def test_f14_dedup_key_fields_unit_pairs_and_null_fallback() -> None:
    r1 = _ChemRec(compound_id="1a", ic50_val="1.0", ic50_unit="uM", notes="first")
    r2 = _ChemRec(compound_id="1a", ic50_val="1000", ic50_unit="nM", notes="second")
    assert _record_dedup_key(
        r1, dedup_key_fields=["compound_id"], unit_pairs=[("ic50_val", "ic50_unit")]
    ) == _record_dedup_key(
        r2, dedup_key_fields=["compound_id"], unit_pairs=[("ic50_val", "ic50_unit")]
    )

    k1 = _record_dedup_key(
        {"compound_id": None, "smiles": "C", "notes": "alpha"},
        dedup_key_fields=["compound_id"],
    )
    k2 = _record_dedup_key(
        {"compound_id": None, "smiles": "C", "notes": "beta"},
        dedup_key_fields=["compound_id"],
    )
    assert k1 != k2

    u1 = _record_dedup_key(
        {"ic50_val": "2", "ic50_unit": "uM"},
        unit_pairs=[("ic50_val", "ic50_unit")],
    )
    u2 = _record_dedup_key(
        {"ic50_val": "2000", "ic50_unit": "nM"},
        unit_pairs=[("ic50_val", "ic50_unit")],
    )
    assert u1 == u2


def test_f17_truncation_auto_switches_without_burning_retries(tmp_path: Path) -> None:
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    trunc_exc = OutputParserException("EOF while parsing JSON")
    trunc_exc.response_metadata = {"finish_reason": "FINISH_REASON_LENGTH"}  # type: ignore[attr-defined]
    mock_structured.invoke.side_effect = [
        trunc_exc,
        _ChemOut(records=[_ChemRec(compound_id="C1", smiles="C")]),
        _ChemOut(records=[]),
    ]
    mock_llm.with_structured_output.return_value = mock_structured

    graph = ExtractionGraph(
        llm=mock_llm,
        output_model=_ChemOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        max_retries=5,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res = graph.run("Doc with C1.", doc_id="doc_f17")
    assert [r.compound_id for r in res["extracted_data"].records] == ["C1"]
    assert mock_structured.invoke.call_count == 3

    with extraction_log_context(doc_id="d"):
        update_extraction_log_context(last_finish_reason="MAX_TOKENS")
        assert _is_truncation_error(ValueError("bad")) is True


def test_f18_compact_cursor_and_dynamic_batches_past_10(tmp_path: Path) -> None:
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    batches = [
        _ChemOut(
            records=[
                _ChemRec(
                    compound_id=f"CMPD_{i}",
                    smiles="CCO",
                    notes=f"LONG_NOTE_MARKER_{i}",
                    ic50_unit="mg/mL",
                )
            ]
        )
        for i in range(13)
    ] + [_ChemOut(records=[])]
    mock_structured.invoke.side_effect = batches
    mock_llm.with_structured_output.return_value = mock_structured

    graph = ExtractionGraph(
        llm=mock_llm,
        output_model=_ChemOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=1,
        max_structured_output_batches=10,
        dedup_key_fields=["compound_id"],
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res = graph.run("13 compounds.", doc_id="doc_f18")
    assert len(res["extracted_data"].records) == 13
    last_instruction = mock_structured.invoke.call_args_list[-1][0][0][-1].content
    assert "CMPD_12" in last_instruction
    assert "LONG_NOTE_MARKER_" not in last_instruction
    assert "mg/mL" not in last_instruction


def test_f19_prefix_alignment_omits_descriptions(tmp_path: Path) -> None:
    graph = ExtractionGraph(
        llm=MagicMock(),
        output_model=_ChemOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=3,
    )
    prep = graph._prepare_input(
        {"doc_id": "doc_p", "document_text": "Plain text", "system_instruction": "SysRule"}
    )
    prep_sys = prep["messages"][0].content
    struct_msgs = graph._build_structured_messages(
        {
            "doc_id": "doc_p",
            "document_text": prep["document_text"],
            "system_instruction": "SysRule",
        },
        "Extract.",
    )
    struct_sys = struct_msgs[0].content
    assert prep_sys.startswith(struct_sys)
    assert "VERBOSE_CHEM_DESC_SMILES" not in prep_sys
    assert "VERBOSE_CHEM_DESC_IC50" not in struct_sys


def test_f20_markush_unreferenced_visual_and_custom_visual_limit(tmp_path: Path) -> None:
    unreferenced = (
        '<visual id="Fig_S1" type="scheme">\n'
        "Intermediate [*:1]c1ccccc1 side reaction\n"
        "</visual>\n\nCompounds 1a-1c showed IC50 = 5 uM."
    )
    assert is_markush_applicable(unreferenced) is False

    referenced = (
        '<visual id="Scheme_1" type="scheme">\n'
        "Core [*:1]c1ccccc1\n"
        "</visual>\n\nAs shown in Scheme 1, compounds 1a-1c have R1 = Me, Et."
    )
    assert is_markush_applicable(referenced) is True

    calls: list[list[str]] = []

    @tool("parse_visuals")
    def _stub_parse(visual_ids: list[str]) -> str:
        """Stub parser."""
        calls.append(list(visual_ids))
        return "ok"

    mock_llm = MagicMock()
    mock_bound = MagicMock()
    mock_bound.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"name": "parse_visuals", "args": {"visual_ids": ["Fig_1"]}, "id": "v1"}],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "parse_visuals", "args": {"visual_ids": ["Fig_2"]}, "id": "v2"}],
        ),
    ]
    mock_llm.bind_tools.return_value = mock_bound
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = _ChemOut(records=[_ChemRec(compound_id="1a")])
    mock_llm.with_structured_output.return_value = mock_structured

    graph = ExtractionGraph(
        llm=mock_llm,
        output_model=_ChemOut,
        ingestion_dir=tmp_path,
        tools=[_stub_parse],
        max_visual_attempts=1,
        max_tool_iterations=4,
        enable_sanity_checks=False,
    )
    state = graph.run("Doc with visuals", doc_id="d_vis")
    assert state["visual_attempts"] == 1
    assert calls == [["Fig_1"]]


def test_f21_tool_dedup_component_role_and_12g_precision() -> None:
    state = {
        "tool_results": [
            {
                "tool": "resolve_iupac_to_smiles",
                "args": {},
                "output": json.dumps(
                    {
                        "resolved": [
                            {"compound_id": "1a", "component_role": "cation", "smiles": "CC"},
                            {"compound_id": "1a", "component_role": "anion", "smiles": "Cl"},
                        ],
                        "errors": [],
                    }
                ),
            }
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "cation" in section
    assert "anion" in section

    assert _normalize_scalar_for_dedup("ic50", "123456.789012") == "123456.789012"
    assert _normalize_scalar_for_dedup("ic50", "123456.789013") == "123456.789013"
    assert _normalize_scalar_for_dedup("ic50", 123456.789012) == 123456.789012


def test_f22_batched_field_level_repair_schema_and_execution(tmp_path: Path) -> None:
    records = [_ChemRec(compound_id=f"C{i}", smiles="BAD[*:1]") for i in range(18)]
    partial = _ChemOut(records=records)
    exc = StructuredOutputSanityError(
        ["smiles: residual dummy atom"],
        partial_output=partial,
        failed_record_indices=list(range(18)),
        field_names=("smiles",),
    )

    mock_llm = MagicMock()
    seen_schemas: list[type] = []

    def _with_struct(schema):
        seen_schemas.append(schema)
        runnable = MagicMock()

        def _invoke(msgs):
            item_cls = schema.model_fields["repairs"].annotation.__args__[0]
            prompt_txt = msgs[-1].content
            repaired_items = []
            for idx in range(18):
                if f"- index {idx}:" in prompt_txt:
                    repaired_items.append(item_cls(index=idx, patches={"smiles": "CCO"}))
            return schema(repairs=repaired_items)

        runnable.invoke.side_effect = _invoke
        return runnable

    mock_llm.with_structured_output.side_effect = _with_struct

    graph = ExtractionGraph(
        llm=mock_llm,
        output_model=_ChemOut,
        ingestion_dir=tmp_path,
        enable_sanity_checks=False,
    )
    repaired = graph._attempt_local_record_repair(
        {"doc_id": "d_rep", "document_text": "Doc", "system_instruction": ""},
        exc,
    )
    assert repaired is not None
    assert len(repaired.records) == 18
    assert all(r.smiles == "CCO" for r in repaired.records)
    assert len(seen_schemas) == 1
    patch_schema = seen_schemas[0].model_json_schema()
    item_def = next(
        v for k, v in patch_schema.get("$defs", {}).items() if k.endswith("PatchItem")
    )
    assert "patches" in item_def["properties"]
    assert "record" not in item_def["properties"]
    # Two batches (15 + 3) invoked via runnable.invoke
    assert mock_llm.with_structured_output.call_count == 1
