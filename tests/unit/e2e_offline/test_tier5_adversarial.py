"""Tier 5 Offline White-Box Adversarial & Cross-Boundary Regression Tests.

Covers T5-B1..T5-B9 fixes and T5-E2/T5-E4/T5-E5/F21-F23 boundary invariants:
- 100% offline, zero paid API calls, domain-neutral (ADR-003), <=100 chars/line.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import dspy
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from ae.core.config.settings import Settings
from ae.core.llm.history_logger import (
    ExtractionHistoryCallbackHandler,
    LLMHistoryRecorder,
    extraction_log_context,
    get_extraction_log_context,
)
from ae.core.schema.config import (
    FieldSpec,
    SchemaConfig,
    resolve_visual_domain_profile,
)
from ae.core.schema.dynamic_models import create_all_models
from ae.core.schema.loader import (
    create_signature,
    load_schema_from_yaml,
    save_schema_to_yaml,
)
from ae.core.schema.tools import DEFAULT_TOOL_REGISTRY, RegisteredToolProvider
from ae.core.storage import AgentRepository, DocumentRepository
from ae.extraction.agent import UniversalExtractor
from ae.extraction.graph import (
    ExtractionGraph,
    _extract_finite_float,
    _is_truncation_error,
    _record_dedup_key,
)
from ae.extraction.manager import AgentManager
from ae.extraction.sanity import (
    StructuredOutputSanityError,
    validate_output_field_validators,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
from ae.ingestion.parsers.gemini.stages import rdkit_validation
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import OracleFinding
from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
    SmilesCorrectionItem,
    SmilesCorrectionResponse,
    validate_and_correct_entities,
)
from ae.semantic_optimization.graph import SemanticOptimizationGraph
from ae.semantic_optimization.models import (
    PromptHarmonizationOutput,
    PromptSectionPatch,
)
from ae.semantic_optimization.signatures import PromptHarmonization
from ae.semantic_optimization.steps.generalization import (
    parse_prompt_sections,
    run_generalization,
)
from ae.syntactic_optimization.dataset_builder import DatasetBuilder
from ae.syntactic_optimization.use_case import (
    OptimizeAgentRequest,
    SyntacticOptimizationUseCase,
)
from tests.unit.e2e_offline.conftest import (
    FakeChatModel,
    make_fake_gemini_client,
    render_schema_yaml,
)
from tests.unit.e2e_offline.test_tier1_semopt_eval import (
    _default_semopt_routes,
    _seed_pos_neg_artifacts,
    _setup_minimal_semopt_workspace,
)


class _T5Rec(BaseModel):
    record_id: str = Field(...)
    entity_label: Optional[str] = Field(default=None)
    value: Optional[str] = Field(default=None)


class _T5Out(BaseModel):
    records: List[_T5Rec] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. T5-B1: Pareto rollback on dataclass FieldSpec
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_pareto_rollback_restores_dataclass_field_spec(tmp_path: Path) -> None:
    eval_schema = tmp_path / "eval_schema.yaml"
    best_dir = tmp_path / "iter_1"
    curr_dir = tmp_path / "iter_2"
    save_schema_to_yaml(
        SchemaConfig(
            name="Rec",
            fields={"val": FieldSpec(type="float", description="Best desc")},
            compare_fields=["val"],
        ),
        best_dir / "generalization" / "candidate_schema.yaml",
    )
    save_schema_to_yaml(
        SchemaConfig(
            name="Rec",
            fields={"val": FieldSpec(type="float", description="Curr desc")},
            compare_fields=["val"],
        ),
        eval_schema,
    )

    class _FakeArtifacts:
        def get_path(self, step: str, sub: str, fname: str, *, iteration: int) -> Path:
            base = best_dir if iteration == 1 else curr_dir
            p = base / step / sub / fname if sub else base / step / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            return p

    graph = SemanticOptimizationGraph.__new__(SemanticOptimizationGraph)
    ctx = SimpleNamespace(artifacts=_FakeArtifacts())
    changed = graph._rollback_column_artifacts_and_schema(
        ctx=ctx,  # type: ignore[arg-type]
        iter_num=2,
        best_k=1,
        regressed_fields=["val"],
        eval_schema_path=eval_schema,
    )
    after = load_schema_from_yaml(eval_schema)
    assert changed is True
    assert after.fields["val"].description == "Best desc"


# ---------------------------------------------------------------------------
# 2. T5-B2: Batched extraction ceiling & consecutive identical batch convergence
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_batched_extraction_respects_ceiling_and_dedup_off_duplicates(
    tmp_path: Path,
) -> None:
    dup_batch = _T5Out(
        records=[
            _T5Rec(record_id="R1", entity_label="A", value="10"),
            _T5Rec(record_id="R2", entity_label="B", value="20"),
        ]
    )
    llm_dup = FakeChatModel(structured_responses=[dup_batch] * 10)
    graph_dup = ExtractionGraph(
        llm=llm_dup,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing1",
        max_tool_iterations=0,
        structured_output_batch_size=2,
        max_structured_output_batches=3,
        enable_record_dedup=False,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res_dup = graph_dup.run("Doc dup.", doc_id="d_dup")
    dup_calls = [c for c in llm_dup.calls if c["mode"] == "structured"]
    assert len(dup_calls) == 2
    assert len(res_dup["extracted_data"].records) == 2

    distinct_batches = [
        _T5Out(records=[_T5Rec(record_id=f"R{i}", entity_label=f"E{i}", value=str(i))])
        for i in range(1, 6)
    ]
    llm_ceil = FakeChatModel(structured_responses=distinct_batches)
    graph_ceil = ExtractionGraph(
        llm=llm_ceil,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing2",
        max_tool_iterations=0,
        structured_output_batch_size=1,
        max_structured_output_batches=3,
        enable_record_dedup=False,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res_ceil = graph_ceil.run("Doc ceil.", doc_id="d_ceil")
    ceil_calls = [c for c in llm_ceil.calls if c["mode"] == "structured"]
    assert len(ceil_calls) == 3
    assert [r.record_id for r in res_ceil["extracted_data"].records] == ["R1", "R2", "R3"]


# ---------------------------------------------------------------------------
# 3. T5-B3: RDKit self-correction & oracle override preserve coordination flag
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_rdkit_correction_preserves_allow_coordination_complexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coord_smi = "c1ccc2c(c1)n(->[Ru])c1ccccc21"
    profile = resolve_visual_domain_profile("coordination_complexes")
    cfg_corr = SimpleNamespace(
        molecules=SimpleNamespace(
            validate_rdkit=True,
            enable_ocsr_oracle=False,
            max_retries=1,
        )
    )
    client_cfg = SimpleNamespace(
        model="gemini-3.8-flash",
        timeout=30,
        max_retries=1,
        retry_delay=0.0,
        silent_error_guard=True,
    )
    client = make_fake_gemini_client(
        monkeypatch,
        client_cfg,
        handlers={
            SmilesCorrectionResponse: SmilesCorrectionResponse(
                corrections=[
                    SmilesCorrectionItem(label="Complex1", corrected_smiles=coord_smi)
                ]
            )
        },
    )
    ents_corr = [ChemicalEntity(label="Complex1", smiles="BAD((", smiles_valid=False)]
    updated_corr, _ = validate_and_correct_entities(
        ents_corr,
        crop_paths=[],
        client=client,
        config=cfg_corr,
        visual_domain_profile=profile,
    )
    assert updated_corr[0].smiles_valid is True
    assert updated_corr[0].rdkit_error is None

    # Deterministic last-resort override path (rdkit_validation.py:773)
    cfg_oracle = SimpleNamespace(
        molecules=SimpleNamespace(
            validate_rdkit=True,
            enable_ocsr_oracle=True,
            enable_chembl_checks=False,
            max_retries=0,
        )
    )
    monkeypatch.setattr(
        rdkit_validation,
        "_call_verify_oracle",
        lambda entities, **_: [
            OracleFinding(
                label=entities[0].label,
                provenance_status="mismatch_flagged",
                passed=False,
                expected_smiles=coord_smi,
                connectivity_conflict=True,
            )
        ],
    )
    monkeypatch.setattr(
        rdkit_validation,
        "_call_reverify_oracle",
        lambda ent, finding, **_: OracleFinding(
            label=ent.label,
            provenance_status="verified",
            passed=True,
            expected_smiles=coord_smi,
        ),
    )
    ents_oracle = [ChemicalEntity(label="Complex2", smiles="BAD((", smiles_valid=False)]
    updated_oracle, _ = validate_and_correct_entities(
        ents_oracle,
        crop_paths=[],
        client=None,
        config=cfg_oracle,
        max_attempts=0,
        visual_domain_profile=profile,
    )
    assert updated_oracle[0].smiles_valid is True
    assert updated_oracle[0].rdkit_error is None


# ---------------------------------------------------------------------------
# 4. T5-B4: ExtractionHistoryCallbackHandler propagates Anthropic stop_reason
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_history_callback_propagates_stop_reason_truncation() -> None:
    msg = AIMessage(content="partial", response_metadata={"stop_reason": "max_tokens"})
    llm_res = LLMResult(
        generations=[
            [ChatGeneration(message=msg, generation_info={"stop_reason": "max_tokens"})]
        ]
    )
    rec = LLMHistoryRecorder()
    hcb = ExtractionHistoryCallbackHandler(recorder=rec)
    with extraction_log_context(doc_id="d1"):
        hcb.on_chat_model_start({}, [[AIMessage(content="hi")]], run_id="r1")
        hcb.on_llm_end(llm_res, run_id="r1")
        assert get_extraction_log_context().get("last_finish_reason") == "max_tokens"
        assert _is_truncation_error(ValueError("parse err")) is True
    assert rec.get_entries()[0]["finish_reason"] == "max_tokens"


# ---------------------------------------------------------------------------
# 5. T5-B5: SyntacticOptimizationUseCase forwards ADR-003 dataset isolation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_syntactic_opt_forwards_dataset_isolation_to_extractor(
    synthetic_dataset_builder: Any,
    isolated_config_builder: Any,
) -> None:
    ds_a = synthetic_dataset_builder(dataset_name="ds_alpha", num_docs=3)
    ds_b = synthetic_dataset_builder(dataset_name="ds_beta", num_docs=3)
    cfg_dir = isolated_config_builder()

    schema_a = SchemaConfig(
        name="ds_alpha_schema",
        instruction_file=str(ds_a["baseline_path"]),
        fields={
            "record_id": FieldSpec(type="str", required=True),
            "val": FieldSpec(type="str", required=False),
            "unit": FieldSpec(type="str", required=False),
        },
        compare_fields=["record_id", "val"],
        dedup_key_fields=["record_id"],
        unit_pairs=[("val", "unit")],
    )
    rec_a, out_a = create_all_models(schema_a)
    sig_a = create_signature(schema_a, rec_a, out_a)

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=DatasetBuilder(document_repo=DocumentRepository(ds_a["ingestion_dir"])),
        agent_manager=AgentManager(agent_repo=AgentRepository(ds_a["dataset_root"] / "agents")),
        enable_preflight_check=False,
    )

    for ds, schema_cfg in ((ds_a, schema_a), (ds_b, load_schema_from_yaml(ds_b["schema_path"]))):
        req = OptimizeAgentRequest(
            task=SimpleNamespace(config=schema_cfg),
            signature_class=sig_a,
            gt_path=ds["gt_path"],
            split_path=ds["splits_path"],
            student_lm=FakeChatModel(),
            num_trials=1,
            seed=42,
            num_candidates=1,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            minibatch=False,
            minibatch_size=1,
            view_data_batch_size=1,
            metric_threshold=1.0,
            init_temperature=0.0,
            max_errors=1,
            config_path=cfg_dir,
            ingestion_dir=ds["ingestion_dir"],
            dataset=ds["dataset_name"],
            dataset_root=ds["dataset_root"],
            pdf_dir=ds["pdf_dir"],
            schema_config=schema_cfg,
        )
        extractor = use_case._create_base_agent(req, sig_a)
        assert isinstance(extractor, UniversalExtractor)
        assert extractor._dataset == ds["dataset_name"]
        assert extractor._dataset_root == ds["dataset_root"]
        assert extractor._pdf_dir == ds["pdf_dir"]
        assert extractor._schema_config is schema_cfg
        graph = extractor._get_or_create_graph()
        assert graph is not None
        assert graph.dataset == ds["dataset_name"]
        assert graph.dataset_root == ds["dataset_root"]
        assert graph.ingestion_dir == ds["ingestion_dir"]
        assert graph.pdf_dir == ds["pdf_dir"]


# ---------------------------------------------------------------------------
# 6. T5-B6: Local record repair None-clear & required-field validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_local_record_repair_none_clear_and_required_validation(
    tmp_path: Path,
) -> None:
    class _DummyRec(BaseModel):
        req_id: str = Field(...)
        note: Optional[str] = Field(default=None)

    class _DummyOut(BaseModel):
        records: List[_DummyRec] = Field(default_factory=list)

    # (a) Dict patch {"note": None} clears optional field cleanly
    llm_clear = FakeChatModel(
        structured_responses=[{"repairs": [{"index": 0, "patches": {"note": None}}]}]
    )
    graph_clear = ExtractionGraph(
        llm=llm_clear,
        output_model=_DummyOut,
        ingestion_dir=tmp_path / "ing_clear",
        enable_sanity_checks=False,
    )
    exc_note = StructuredOutputSanityError(
        "bad note",
        reasons=["bad note"],
        field_names=("note",),
        failed_record_indices=[0],
        partial_output=_DummyOut(
            records=[_DummyRec(req_id="R1", note="bad"), _DummyRec(req_id="R2", note="ok")]
        ),
    )
    repaired_clear = graph_clear._attempt_local_record_repair(
        {"doc_id": "d_clear", "document_text": "Doc", "system_instruction": ""},  # type: ignore[arg-type]
        exc_note,
    )
    assert repaired_clear is not None
    assert repaired_clear.records[0].note is None
    assert repaired_clear.records[0].req_id == "R1"

    # (b) BaseModel patch setting required req_id=None is rejected by Pydantic validation
    def _null_req_handler(_msgs: Any, *, schema: Any, **_kw: Any) -> Any:
        item_cls = schema.model_fields["repairs"].annotation.__args__[0]
        patch_cls = item_cls.model_fields["patches"].annotation
        patch_bm = patch_cls(req_id=None)
        return schema(repairs=[item_cls(index=0, patches=patch_bm)])

    llm_req = FakeChatModel(structured_handler=_null_req_handler)
    graph_req = ExtractionGraph(
        llm=llm_req,
        output_model=_DummyOut,
        ingestion_dir=tmp_path / "ing_req",
        enable_sanity_checks=False,
    )
    exc_req = StructuredOutputSanityError(
        "bad req_id",
        reasons=["bad req_id"],
        field_names=("req_id",),
        failed_record_indices=[0],
        partial_output=_DummyOut(
            records=[_DummyRec(req_id="BAD", note="ok"), _DummyRec(req_id="R2", note="ok")]
        ),
    )
    repaired_req = graph_req._attempt_local_record_repair(
        {"doc_id": "d_req", "document_text": "Doc", "system_instruction": ""},  # type: ignore[arg-type]
        exc_req,
    )
    assert repaired_req is None


# ---------------------------------------------------------------------------
# 7. T5-B7: Headerless PromptHarmonization patch preserves section header
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_prompt_harmonization_preserves_section_header_on_headerless_patch(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={"attr_01": {"type": "str", "required": False}},
        resume=False,
    )
    ctx = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    routes = _default_semopt_routes(ws["fields"])
    routes[PromptHarmonization] = lambda **_kw: SimpleNamespace(
        harmonization=PromptHarmonizationOutput(
            patches=[
                PromptSectionPatch(
                    section="RECORD SELECTION",
                    content="Extract only active rows.",
                )
            ],
            harmonization_notes=["Headerless patch"],
        )
    )
    dspy_predict_router(routes)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)

    final_prompt = ctx.generated_prompt_path.read_text(encoding="utf-8")
    parsed_keys = [
        k for k, _ in parse_prompt_sections(final_prompt, known_upper_fields={"ATTR_01"})
    ]
    assert "RECORD SELECTION" in parsed_keys
    assert "Extract only active rows." in final_prompt


# ---------------------------------------------------------------------------
# 8. T5-B8: Sanity validates nested SubRecord field validators
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_sanity_validates_nested_subrecord_field_validators() -> None:
    class _Inner(BaseModel):
        x: int = Field(...)

        @field_validator("x")
        @classmethod
        def _must_be_positive(cls, v: int) -> int:
            if v <= 0:
                raise ValueError("x must be > 0")
            return v

    class _Outer(BaseModel):
        inner: Optional[_Inner] = None
        items: List[_Inner] = Field(default_factory=list)
        mapping: Dict[str, _Inner] = Field(default_factory=dict)

    class _Out(BaseModel):
        records: List[_Outer] = Field(default_factory=list)

    bad_single = _Out.model_construct(
        records=[_Outer.model_construct(inner=_Inner.model_construct(x=-5), items=[], mapping={})]
    )
    with pytest.raises(StructuredOutputSanityError):
        validate_output_field_validators(bad_single, output_model=_Out)

    bad_list = _Out.model_construct(
        records=[
            _Outer.model_construct(inner=None, items=[_Inner.model_construct(x=-2)], mapping={})
        ]
    )
    with pytest.raises(StructuredOutputSanityError):
        validate_output_field_validators(bad_list, output_model=_Out)

    bad_dict = _Out.model_construct(
        records=[
            _Outer.model_construct(
                inner=None, items=[], mapping={"k": _Inner.model_construct(x=-1)}
            )
        ]
    )
    with pytest.raises(StructuredOutputSanityError):
        validate_output_field_validators(bad_dict, output_model=_Out)

    # Declarative FieldSpec validator on SubRecord (retry + nullify)
    cfg_retry = SchemaConfig(
        name="sub_retry",
        fields={
            "detail": FieldSpec(
                type="SubRecord",
                required=False,
                sub_fields={
                    "reading": FieldSpec(
                        type="str",
                        required=False,
                        validators=[{"name": "numeric_quantity", "on_error": "retry"}],
                    )
                },
            )
        },
        compare_fields=["detail"],
    )
    rec_retry, out_retry = create_all_models(cfg_retry)
    sub_cls_retry = rec_retry.model_fields["detail"].annotation.__args__[0]
    bad_decl = out_retry.model_construct(
        records=[rec_retry.model_construct(detail=sub_cls_retry.model_construct(reading="bad"))]
    )
    with pytest.raises(StructuredOutputSanityError):
        validate_output_field_validators(bad_decl, output_model=out_retry)

    cfg_null = SchemaConfig(
        name="sub_nullify",
        fields={
            "detail": FieldSpec(
                type="SubRecord",
                required=False,
                sub_fields={
                    "reading": FieldSpec(
                        type="str",
                        required=False,
                        validators=[{"name": "numeric_quantity", "on_error": "nullify"}],
                    )
                },
            )
        },
        compare_fields=["detail"],
    )
    rec_null, out_null = create_all_models(cfg_null)
    sub_cls_null = rec_null.model_fields["detail"].annotation.__args__[0]
    null_target = out_null.model_construct(
        records=[rec_null.model_construct(detail=sub_cls_null.model_construct(reading="bad"))]
    )
    res_null = validate_output_field_validators(null_target, output_model=out_null)
    assert res_null.records[0].detail.reading is None


# ---------------------------------------------------------------------------
# 9. T5-B9: Dedup comma decimals & Pint offset temperature units
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_dedup_normalizes_comma_decimals_and_offset_temp_units() -> None:
    assert _extract_finite_float("1,5") == 1.5
    assert _extract_finite_float("1,000") is None

    k_c = _record_dedup_key({"temp": "25", "temp_unit": "°C"})
    k_degc = _record_dedup_key({"temp": "25", "temp_unit": "degC"})
    k_k = _record_dedup_key({"temp": "298.15", "temp_unit": "K"})
    assert k_c == k_degc == k_k

    k_mg = _record_dedup_key({"dose": "1,5", "dose_unit": "mg"})
    k_ug = _record_dedup_key({"dose": "1500", "dose_unit": "ug"})
    assert k_mg == k_ug


# ---------------------------------------------------------------------------
# 10. T5-E2: ArtifactManager stage_meta corruption vs missing with fingerprint
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_artifact_stage_meta_corruption_vs_missing_with_fingerprint(
    tmp_path: Path,
) -> None:
    mgr = ArtifactManager("doc1", base_dir=tmp_path)
    stage_dir = mgr.stage_dir("manifest_visuals")
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "manifest.json").write_text("{}", encoding="utf-8")
    meta_path = mgr.stage_meta_path("manifest_visuals")
    fp = {"m": "v2"}

    # Missing .stage_meta.json: is_stage_cache_valid=False, legacy has_valid_stage_meta=True
    assert mgr.is_stage_cache_valid("manifest_visuals", fingerprint=fp) is False
    assert mgr.has_valid_stage_meta("manifest_visuals", fingerprint=fp) is True

    # Corrupt JSON
    meta_path.write_text("{corrupt", encoding="utf-8")
    assert mgr.is_stage_cache_valid("manifest_visuals", fingerprint=fp) is False
    assert mgr.has_valid_stage_meta("manifest_visuals", fingerprint=fp) is False

    # Non-dict JSON []
    meta_path.write_text("[]", encoding="utf-8")
    assert mgr.is_stage_cache_valid("manifest_visuals", fingerprint=fp) is False
    assert mgr.has_valid_stage_meta("manifest_visuals", fingerprint=fp) is False

    # Stale schema_version
    meta_path.write_text(
        json.dumps({"schema_version": 999, "fingerprint": fp}),
        encoding="utf-8",
    )
    assert mgr.is_stage_cache_valid("manifest_visuals", fingerprint=fp) is False
    assert mgr.has_valid_stage_meta("manifest_visuals", fingerprint=fp) is False


# ---------------------------------------------------------------------------
# 11. T5-E4: Prefix cache alignment (1-col vs 64-col) & Basket 1A invariants
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_prefix_cache_alignment_1col_vs_64col_and_basket1a_invariants(
    wide_schema_builder: Any,
    isolated_config_builder: Any,
    tmp_path: Path,
) -> None:
    cfg_dir = isolated_config_builder()
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    assert settings.extraction.execution.structured_output_batch_size == 0
    assert settings.ingestion.execution.use_batch_api is False
    assert settings.semantic_optimization.tier_4a_model is None
    assert settings.extraction.execution.enable_record_dedup is True

    for num_cols in (1, 64):
        if num_cols == 1:
            spec: Dict[str, Any] = {
                "fields": {
                    "col_01": {
                        "type": "str",
                        "required": False,
                        "description": "UNIQUE_1COL_DESC",
                    }
                },
                "compare_fields": ["col_01"],
            }
        else:
            spec = wide_schema_builder(num_cols, include_complex=False)
        sp = tmp_path / f"schema_{num_cols}.yaml"
        sp.write_text(render_schema_yaml(f"wide_{num_cols}", spec), encoding="utf-8")
        _, out_cls = create_all_models(load_schema_from_yaml(sp))

        llm = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "t_fin", "name": "finalize_evidence", "args": {"confirm": True}}
                    ],
                )
            ],
            structured_responses=[out_cls(records=[{"col_01": "V1"}])],
        )
        graph = ExtractionGraph(
            llm=llm,
            output_model=out_cls,
            ingestion_dir=tmp_path / f"ing_{num_cols}",
            max_tool_iterations=2,
            enable_sanity_checks=False,
        )
        assert graph.use_streaming is True
        doc_with_visual = (
            f"<!-- document_id: d_{num_cols} -->\n\n"
            '<visual id="Table_1" type="table">\nTable 1\n> metrics\n</visual>'
        )
        graph.run(doc_with_visual, doc_id=f"d_{num_cols}", system_instruction="SYS_ANCHOR")
        prefixes = [c["system_prefix"] for c in llm.calls if c["system_prefix"]]
        assert len(prefixes) >= 2
        assert len(set(prefixes)) == 1


# ---------------------------------------------------------------------------
# 12. F21/F23 boundary: Domain tool error dedup & reminder budget isolation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_domain_tool_error_dedup_and_reminder_budget_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_made: List[str] = []

    @tool("synthetic_lookup")
    def synthetic_lookup(query: str) -> str:
        """Resolve synthetic query."""
        calls_made.append(query)
        if len(calls_made) == 1:
            return json.dumps({"error": "transient failure"})
        return json.dumps({"resolved": [f"ok:{query}"]})

    monkeypatch.setitem(
        DEFAULT_TOOL_REGISTRY._providers,
        "synthetic_lookup",
        RegisteredToolProvider(
            name="synthetic_lookup",
            build_tool=lambda **_: synthetic_lookup,
            is_applicable=lambda _txt: True,
            policy_hint="Call synthetic_lookup for query codes.",
            auto_remind=True,
        ),
    )

    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "finalize_evidence", "args": {"confirm": True}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c2", "name": "synthetic_lookup", "args": {"query": "Q1"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c3", "name": "synthetic_lookup", "args": {"query": "Q1"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c4", "name": "synthetic_lookup", "args": {"query": "Q1"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c5", "name": "finalize_evidence", "args": {"confirm": True}}
                ],
            ),
        ],
        structured_responses=[_T5Out(records=[_T5Rec(record_id="R1", value="ok:Q1")])],
    )

    graph = ExtractionGraph(
        llm=llm,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_tool",
        tools=["synthetic_lookup"],
        max_tool_iterations=6,
        enable_sanity_checks=False,
    )
    state = graph.run("Doc needing synthetic_lookup.", doc_id="d_tool")
    assert state.get("domain_reminder_sent") is True
    assert state.get("domain_reminder_ever_sent") is True
    # Transient error was NOT recorded in executed_tool_signatures so retry ran (calls_made == 2),
    # and 3rd identical call was deduplicated (not invoked again)
    assert calls_made == ["Q1", "Q1"]
    assert len(state.get("executed_tool_signatures", [])) == 1
    tool_msgs = [m for m in state["messages"] if getattr(m, "type", "") == "tool"]
    reminders = [m for m in tool_msgs if "ACTION REQUIRED" in str(m.content)]
    assert len(reminders) == 1
    # First reminder intercept is free (tool_iterations only increments for c2, c3, c5 -> 3 or 4)
    assert any("0/6 tool iteration(s) used" in str(m.content) for m in reminders)


# ---------------------------------------------------------------------------
# 13. T5-E5: SemOpt early-stop gating & best_k schema/prompt sync
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_semopt_early_stop_min_docs_strict_f1_and_schema_sync(
    tmp_path: Path,
) -> None:
    graph = SemanticOptimizationGraph.__new__(SemanticOptimizationGraph)
    graph.f1_threshold = 0.90
    graph.min_train_docs = 6
    graph.strict_f1_threshold = 0.85
    graph.context = SimpleNamespace(min_train_docs=6, strict_f1_threshold=0.85)

    # Too few active docs -> False despite high F1 & strict F1
    assert (
        graph._early_stop_criteria_met(
            {
                "val_f1_history": [0.95],
                "val_strict_f1_history": [0.92],
                "train_doc_ids": [f"d{i}" for i in range(8)],
                "active_doc_ids": ["d0", "d1", "d2"],
                "f1_threshold": 0.90,
            }
        )
        is False
    )

    # Enough docs, but strict F1 below threshold -> False
    assert (
        graph._early_stop_criteria_met(
            {
                "val_f1_history": [0.95],
                "val_strict_f1_history": [0.80],
                "train_doc_ids": [f"d{i}" for i in range(8)],
                "active_doc_ids": [f"d{i}" for i in range(6)],
                "f1_threshold": 0.90,
            }
        )
        is False
    )

    # Both min_train_docs and strict_f1_threshold satisfied -> True
    assert (
        graph._early_stop_criteria_met(
            {
                "val_f1_history": [0.95],
                "val_strict_f1_history": [0.90],
                "train_doc_ids": [f"d{i}" for i in range(8)],
                "active_doc_ids": [f"d{i}" for i in range(6)],
                "f1_threshold": 0.90,
            }
        )
        is True
    )

    # _sync_iteration_generalization_from_best restores eval_schema_path & generated_path to best_k
    best_dir = tmp_path / "iter_1"
    curr_dir = tmp_path / "iter_2"
    eval_schema = tmp_path / "eval_schema.yaml"
    generated_path = tmp_path / "generated_instruction.txt"

    save_schema_to_yaml(
        SchemaConfig(
            name="SyncRec",
            fields={"val": FieldSpec(type="float", description="Best schema")},
            compare_fields=["val"],
        ),
        best_dir / "generalization" / "candidate_schema.yaml",
    )
    save_schema_to_yaml(
        SchemaConfig(
            name="SyncRec",
            fields={"val": FieldSpec(type="float", description="Curr schema")},
            compare_fields=["val"],
        ),
        eval_schema,
    )
    best_prompt_art = best_dir / "generalization" / "candidate_prompt.txt"
    best_prompt_art.parent.mkdir(parents=True, exist_ok=True)
    best_prompt_art.write_text("BEST_PROMPT_TEXT\n", encoding="utf-8")

    class _SyncArtifacts:
        def get_path(self, step: str, sub: str, fname: str, *, iteration: int) -> Path:
            base = best_dir if iteration == 1 else curr_dir
            p = base / step / sub / fname if sub else base / step / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            return p

        def get_phase_dir(self, step: str, sub: str, *, iteration: int) -> Path:
            base = best_dir if iteration == 1 else curr_dir
            p = base / step / sub
            p.mkdir(parents=True, exist_ok=True)
            return p

    ctx = SimpleNamespace(artifacts=_SyncArtifacts())
    graph._sync_iteration_generalization_from_best(
        ctx=ctx,  # type: ignore[arg-type]
        iter_num=2,
        best_k=1,
        best_prompt="BEST_PROMPT_TEXT\n",
        eval_schema_path=eval_schema,
        generated_path=generated_path,
    )
    assert generated_path.read_text(encoding="utf-8") == "BEST_PROMPT_TEXT\n"
    assert load_schema_from_yaml(eval_schema).fields["val"].description == "Best schema"
