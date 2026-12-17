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
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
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


def _seed_valid_stage34_metas(
    artifacts: ArtifactManager,
    cfg: Any,
    *,
    visual_domain_profile: Any = None,
    parse_visuals_subdir: str | None = None,
) -> None:
    """Stamp valid Stage 03/04 metadata for pre-seeded fixtures."""
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint(
            "segment_and_crop_visuals_elements",
            cfg,
            visual_domain_profile=visual_domain_profile,
        ),
    )
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals",
            cfg,
            visual_domain_profile=visual_domain_profile,
            parse_visuals_subdir=parse_visuals_subdir or artifacts.parse_dir.name,
        ),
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

    # Missing .stage_meta.json: fail-closed for both APIs
    assert mgr.is_stage_cache_valid("manifest_visuals", fingerprint=fp) is False
    assert mgr.has_valid_stage_meta("manifest_visuals", fingerprint=fp) is False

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


# ---------------------------------------------------------------------------
# 14. Fix Batch 1 (BUG-004): Markush R=H N-heterocycles, stereo & validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_bug004_markush_r_h_heterocycles_stereo_and_validation() -> None:
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import rdMolDescriptors

    from ae.core.schema.domain_tools.chemistry import assemble_markush_single

    heterocycle_cases = [
        ("c1ccc2c(c1)ccn2[*:1]", "c1ccc2[nH]ccc2c1", "C8H7N"),
        ("c1cccn1[*:1]", "c1cc[nH]c1", "C4H5N"),
        ("c1ccnn1[*:1]", "c1cn[nH]c1", "C3H4N2"),
        ("c1cncn1[*:1]", "c1c[nH]cn1", "C3H4N2"),
        ("c1ncnn1[*:1]", "c1nc[nH]n1", "C2H3N3"),
        ("c1ccc2c(c1)n([*:1])c1ccccc21", "c1ccc2c(c1)[nH]c1ccccc12", "C12H9N"),
    ]
    for scaf, expected_smi, expected_formula in heterocycle_cases:
        for h_token in ("H", "[H][*:1]", "[*:1]H"):
            smi, err = assemble_markush_single(scaf, {"1": h_token})
            assert err is None, f"Unexpected error for {scaf} with {h_token}: {err}"
            assert smi == expected_smi
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            assert all(a.GetNumRadicalElectrons() == 0 for a in mol.GetAtoms())
            assert rdMolDescriptors.CalcMolFormula(mol) == expected_formula

    # Chiral, bracketed NH, and E/Z alkene scaffolds with R = H
    stereo_cases = [
        ("C[C@@](Cl)(F)[*:1]", "C[C@H](F)Cl"),
        ("C[C@@H](F)[*:1]", "CCF"),
        ("CC(=O)[NH][*:1]", "CC(N)=O"),
        ("F/C=C(/[*:1])Cl", "F/C=C\\Cl"),
    ]
    for scaf, expected_smi in stereo_cases:
        smi, err = assemble_markush_single(scaf, {"1": "H"})
        assert err is None, f"Unexpected error for {scaf}: {err}"
        assert smi == expected_smi
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        assert all(a.GetNumRadicalElectrons() == 0 for a in mol.GetAtoms())

    # Multi-site N-heterocycle with R=H on N and R=H or R=Me on ring
    smi_hh, err_hh = assemble_markush_single(
        "c1([*:2])ccc2c(c1)ccn2[*:1]", {"1": "H", "2": "H"}
    )
    assert err_hh is None and smi_hh == "c1ccc2[nH]ccc2c1"

    smi_hme, err_hme = assemble_markush_single(
        "c1([*:2])ccc2c(c1)ccn2[*:1]", {"1": "H", "2": "[*:2]C"}
    )
    assert err_hme is None and smi_hme == "Cc1ccc2[nH]ccc2c1"

    # Error rejections: extra key, scaffold without dummies, H on multiple bond
    bad_extra, err_extra = assemble_markush_single(
        "[*:1]c1ccccc1", {"1": "[*:1]C", "2": "[*:2]F"}
    )
    assert bad_extra is None and err_extra is not None

    bad_nodummy, err_nodummy = assemble_markush_single("c1ccccc1", {"1": "H"})
    assert bad_nodummy is None and err_nodummy is not None

    bad_double, err_double = assemble_markush_single("CC=[*:1]", {"1": "H"})
    assert bad_double is None and err_double is not None

    bad_triple, err_triple = assemble_markush_single("CC#[*:1]", {"1": "H"})
    assert bad_triple is None and err_triple is not None

    # Multiple-bond non-H substituent remains supported
    ok_double, err_ok_double = assemble_markush_single("CC=[*:1]", {"1": "[*:1]=C"})
    assert err_ok_double is None and ok_double == "C=CC"


# ---------------------------------------------------------------------------
# 15. Fix Batch 2 (BUG-005..BUG-008): Distiller, Manager, UsedTools, SourceTracking
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_t5_bug005_bug006_distilled_save_load_and_tool_signature_json(
    tmp_path: Path,
) -> None:
    from ae.core.exceptions import UseCaseExecutionError
    from ae.extraction.agent import _extract_used_tools_from_graph_state

    instr_file = tmp_path / "instr.txt"
    base_instr = "Extract target measurements accurately."
    instr_file.write_text(base_instr, encoding="utf-8")
    cfg = SchemaConfig(
        name="T5Distill",
        fields={
            "record_id": FieldSpec(type="str", required=True),
            "value": FieldSpec(type="str", required=False),
        },
        compare_fields=["record_id", "value"],
        instruction_file=str(instr_file),
    )
    rec_cls, out_cls = create_all_models(cfg)
    sig_cls = create_signature(cfg, rec_cls, out_cls, instruction=base_instr)
    task = {"config": cfg, "signature": sig_cls}

    # UniversalExtractor.save() without instruction_file hashes distilled instruction into meta.json
    dist_agent = UniversalExtractor(sig_cls)
    rule = "Always keep units verbatim."
    dist_instr = f"{base_instr}\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n- {rule}"
    dist_agent.prog.predict.signature = dist_agent.prog.predict.signature.with_instructions(
        dist_instr
    )
    dist_agent.distillation_metadata = {"optimizer": "distill", "accepted_iterations": 1}

    repo = AgentRepository(agents_dir=tmp_path / "agents")
    agent_path = repo.agents_dir / "agent_distilled.json"
    dist_agent.save(agent_path, schema_config=None, model_version="distill")

    manager = AgentManager(agent_repo=repo)
    loaded = manager.load_agent_as_object(agent_path, task=task)
    assert rule in loaded.prog.predict.signature.instructions

    # Different base prompt without allow_instruction_mismatch must fail even for legacy dist_meta
    other_instr_file = tmp_path / "other.txt"
    other_instr = "Different base prompt."
    other_instr_file.write_text(other_instr, encoding="utf-8")
    other_cfg = SchemaConfig(
        name="T5Distill",
        fields=cfg.fields,
        compare_fields=["record_id", "value"],
        instruction_file=str(other_instr_file),
    )
    other_sig = create_signature(other_cfg, rec_cls, out_cls, instruction=other_instr)
    with pytest.raises(UseCaseExecutionError) as exc_info:
        manager.load_agent_as_object(
            agent_path, task={"config": other_cfg, "signature": other_sig}
        )
    assert isinstance(exc_info.value.__cause__, ValueError)

    # BUG-006: JSON tool signatures must parse tool name cleanly without '{"args"' garbage
    json_sig_markush = ExtractionGraph._tool_call_signature(
        "assemble_markush_smiles", {"scaffolds": ["c1ccccc1[*:1]"]}
    )
    json_sig_finalize = ExtractionGraph._tool_call_signature("finalize_evidence", {})
    used = _extract_used_tools_from_graph_state(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "parse_visuals", "args": {"visual_ids": ["Table_1"]}, "id": "1"},
                        {"name": "assemble_markush_smiles", "args": {}, "id": "2"},
                    ],
                )
            ],
            "completed_visuals": ["Table_1"],
            "executed_tool_signatures": [
                json_sig_markush,
                json_sig_finalize,
                '{"args": {"x": 1}}',
                "legacy_tool:key",
            ],
        }
    )
    assert used == [
        "parse_visuals",
        "parse_visuals:Table_1",
        "assemble_markush_smiles",
        "legacy_tool",
    ]
    assert not any('{"args"' in item for item in used)


@pytest.mark.unit
def test_t5_bug007_source_tracking_dict_with_source_alias_and_fallback(
    tmp_path: Path,
) -> None:
    cfg = SchemaConfig(
        name="T5SourceTrack",
        fields={
            "record_id": FieldSpec(type="str", required=True),
            "entity_label": FieldSpec(type="str", required=False),
            "value": FieldSpec(type="str", required=False),
        },
        compare_fields=["record_id", "value"],
    )
    _, out_cls = create_all_models(cfg)
    sig_cls = create_signature(cfg, *create_all_models(cfg), instruction="Extract records.")

    # 1. Plain dict response with source_evidence must NOT be silently dropped
    llm_dict = FakeChatModel(
        structured_responses=[
            {
                "records": [
                    {
                        "record_id": "R1",
                        "entity_label": "Alpha",
                        "value": "42",
                        "source_evidence": "Alpha had value 42",
                    }
                ]
            }
        ]
    )
    graph_dict = ExtractionGraph(
        llm=llm_dict,
        output_model=out_cls,
        ingestion_dir=tmp_path / "ing_dict",
        max_tool_iterations=0,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        enable_sanity_checks=False,
        retry_delay=0.0,
    )
    res_dict = graph_dict.run(
        "<!-- document_id: doc_dict -->\n\nAlpha had value 42.", doc_id="doc_dict"
    )
    assert len(res_dict["extracted_data"].records) == 1
    assert res_dict["extracted_data"].records[0].record_id == "R1"
    assert not hasattr(res_dict["extracted_data"].records[0], "source_evidence")
    st_dict = graph_dict.get_last_source_tracking("doc_dict")
    assert st_dict is not None
    assert st_dict["total_records"] == 1
    assert st_dict["grounded_count"] == 1

    # 2. WithSource wrapper must preserve BaseOutput.normalize_records_input & AliasChoices
    tracked_model, is_tracked = graph_dict._get_source_tracked_output_model()
    assert is_tracked is True
    via_alias = tracked_model.model_validate(
        {"experiments": [{"record_id": "R2", "value": "10", "source_evidence": "R2 10"}]}
    )
    assert len(via_alias.records) == 1
    assert via_alias.records[0].record_id == "R2"
    via_list = tracked_model.model_validate(
        [{"record_id": "R3", "value": "20", "source_evidence": "R3 20"}]
    )
    assert len(via_list.records) == 1
    assert via_list.records[0].record_id == "R3"

    llm_alias = FakeChatModel(
        structured_responses=[
            {"experiments": [{"record_id": "R2", "value": "10", "source_evidence": "R2 value 10"}]},
        ]
    )
    graph_alias = ExtractionGraph(
        llm=llm_alias,
        output_model=out_cls,
        ingestion_dir=tmp_path / "ing_alias",
        max_tool_iterations=0,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        enable_sanity_checks=False,
        retry_delay=0.0,
    )
    res_alias = graph_alias.run(
        "<!-- document_id: doc_alias -->\n\nR2 value 10.", doc_id="doc_alias"
    )
    assert [r.record_id for r in res_alias["extracted_data"].records] == ["R2"]
    st_alias = graph_alias.get_last_source_tracking("doc_alias")
    assert st_alias is not None and st_alias["grounded_count"] == 1

    # 3. Stale source_tracking must be cleared on sanity failure and DSPy fallback
    class _StrictRec(BaseModel):
        record_id: str
        value: Optional[str] = None

        @field_validator("value")
        @classmethod
        def _check_val(cls, v: Any) -> Any:
            if v == "POISON":
                raise ValueError("poison")
            return v

    class _StrictOut(BaseModel):
        records: List[_StrictRec] = Field(default_factory=list)

    llm_fail = FakeChatModel(
        structured_responses=[
            {"records": [{"record_id": "R1", "value": "10", "source_evidence": "R1 is 10"}]},
            {
                "records": [
                    {"record_id": "R1", "value": "POISON", "source_evidence": "R1 is POISON"}
                ]
            },
            {
                "records": [
                    {"record_id": "R1", "value": "POISON", "source_evidence": "R1 is POISON"}
                ]
            },
        ]
    )
    graph_fail = ExtractionGraph(
        llm=llm_fail,
        output_model=_StrictOut,
        ingestion_dir=tmp_path / "ing_fail",
        max_tool_iterations=0,
        max_retries=0,
        retry_delay=0.0,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        enable_sanity_checks=False,
        enable_field_validators=True,
    )
    # First run succeeds and caches source tracking for doc_leak
    graph_fail.run("<!-- document_id: doc_leak -->\n\nR1 is 10.", doc_id="doc_leak")
    assert graph_fail.get_last_source_tracking("doc_leak") is not None

    # Second run fails validation: stale tracking for doc_leak must NOT survive!
    ext = UniversalExtractor(sig_cls)
    ext._graph = graph_fail
    ext.prog = lambda document_text: dspy.Prediction(  # type: ignore[assignment]
        extracted_data=_StrictOut(records=[_StrictRec(record_id="R1", value="fallback")])
    )
    fallback_pred = ext.forward("<!-- document_id: doc_leak -->\n\nR1 is POISON.")
    assert fallback_pred.extracted_data.records[0].value == "fallback"
    assert graph_fail.get_last_source_tracking("doc_leak") is None


@pytest.mark.unit
def test_t5_bug008_distiller_zero_iter_strict_pareto_and_dict_records(
    tmp_path: Path,
) -> None:
    from ae.core.evaluation.matcher import RecordMatcher
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
    )

    schema_cfg = SchemaConfig(
        name="T5DistillPareto",
        fields={
            "compound_id": FieldSpec(
                type="str", required=True, description="CPSE compound id description"
            ),
            "value": FieldSpec(
                type="str", required=True, description="CPSE numeric value description"
            ),
        },
        compare_fields=["compound_id", "value"],
    )
    rec_cls, out_cls = create_all_models(schema_cfg)
    sig_cls = create_signature(schema_cfg, rec_cls, out_cls, instruction="Extract compounds.")

    trainset = [
        dspy.Example(
            doc_id="tr1",
            document_text="<!-- document_id: tr1 -->\n\n1a value 8",
            extracted_data=out_cls(records=[rec_cls(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="va1",
            document_text="<!-- document_id: va1 -->\n\n2a value 16",
            extracted_data=out_cls(records=[rec_cls(compound_id="2a", value="16")]),
        ).with_inputs("document_text"),
        dspy.Example(
            doc_id="va2",
            document_text="<!-- document_id: va2 -->\n\n3a value 32",
            extracted_data=out_cls(records=[rec_cls(compound_id="3a", value="32")]),
        ).with_inputs("document_text"),
    ]

    # 1. Zero accepted iterations must NOT inject schema_config descriptions or _ae_distillation
    class _BaselineStudent(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            if "tr1" in document_text:
                return dspy.Prediction(extracted_data=out_cls(records=[]))
            if "va1" in document_text:
                return dspy.Prediction(
                    extracted_data=out_cls(records=[rec_cls(compound_id="2a", value="16")])
                )
            return dspy.Prediction(
                extracted_data=out_cls(records=[rec_cls(compound_id="3a", value="32")])
            )

    matcher_real = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )

    class _RealMetric:
        def __init__(self) -> None:
            self.matcher = matcher_real

    dist_zero = ErrorDrivenDistiller(
        metric=_RealMetric(),
        proposer_fn=lambda *_a: StudentDistillationPatch(),
        config=DistillationConfig(max_iterations=1),
        schema_config=schema_cfg,
        artifacts_dir=tmp_path / "dist_zero",
    )
    student_zero = _BaselineStudent(sig_cls)
    best_zero, res_zero = dist_zero.distill(
        student_agent=student_zero, trainset=trainset, valset=valset
    )
    assert res_zero.accepted_iterations == 0
    assert best_zero.distilled_field_descriptions == {}
    assert best_zero.distillation_metadata == {}
    assert "_ae_distillation" not in best_zero.dump_state()

    # 2. _evaluate_split handles dict records & crashed docs; strict_f1 gate blocks collapse
    class _DictStrictAgent(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            instr = self.prog.predict.signature.instructions
            if "SOFT_ONLY_RULE" in instr:
                return dspy.Prediction(
                    extracted_data={"records": [{"compound_id": "2a", "value": "SOFT_PARAPHRASE"}]}
                )
            if "CRASH_VA2" in instr and "va2" in document_text:
                raise RuntimeError("candidate crashed on va2")
            if "va1" in document_text:
                return dspy.Prediction(
                    extracted_data={"records": [{"compound_id": "2a", "value": "16"}]}
                )
            if "va2" in document_text:
                return dspy.Prediction(
                    extracted_data={"records": [{"compound_id": "3a", "value": "32"}]}
                )
            return dspy.Prediction(extracted_data={"records": []})

    class _JudgeLikeMatcher:
        fields = ["compound_id", "value"]

        def get_detailed_report(
            self, preds: Any, gts: Any, include_diagnostics: bool = False
        ) -> Dict[str, Any]:
            if not preds:
                return {
                    "f1": 0.0,
                    "strict_f1": 0.0,
                    "field_correct": {"compound_id": 0, "value": 0},
                    "field_total": {"compound_id": len(gts), "value": len(gts)},
                    "pair_results": [],
                }
            # Verify _to_matcher_records converted dict -> attribute object
            assert hasattr(preds[0], "value")
            if preds[0].value == "SOFT_PARAPHRASE":
                return {
                    "f1": 1.0,
                    "strict_f1": 0.2,
                    "field_correct": {"compound_id": 1, "value": 1},
                    "field_total": {"compound_id": 1, "value": 1},
                    "pair_results": [],
                }
            return {
                "f1": 0.8,
                "strict_f1": 0.8,
                "field_correct": {"compound_id": 1, "value": 1},
                "field_total": {"compound_id": 1, "value": 1},
                "pair_results": [],
            }

    class _JudgeMetric:
        def __init__(self) -> None:
            self.matcher = _JudgeLikeMatcher()

    # _evaluate_split directly on dict records must score 0.8 (not 0.0)
    dist_strict = ErrorDrivenDistiller(
        metric=_JudgeMetric(),
        proposer_fn=lambda *_a: StudentDistillationPatch(
            global_rules_add=["SOFT_ONLY_RULE"],
            rationale="Raise soft F1 at expense of strict F1",
        ),
        config=DistillationConfig(max_iterations=1, min_improvement=0.05),
        schema_config=schema_cfg,
    )
    avg_dict, _, _, _, _ = dist_strict._evaluate_split(_DictStrictAgent(sig_cls), valset)
    assert avg_dict == pytest.approx(0.8)

    # strict_f1 drop (0.8 -> 0.2) must reject patch even when soft f1 rises (0.8 -> 1.0)
    _, res_strict = dist_strict.distill(
        student_agent=_DictStrictAgent(sig_cls), trainset=trainset, valset=valset
    )
    assert res_strict.accepted_iterations == 0

    # Exception on va2 must count va2 GT fields into ft_sum (field score 1.0 -> 0.5)
    dist_crash = ErrorDrivenDistiller(
        metric=_RealMetric(),
        proposer_fn=lambda *_a: StudentDistillationPatch(global_rules_add=["CRASH_VA2"]),
        config=DistillationConfig(max_iterations=1, min_improvement=0.0),
        schema_config=schema_cfg,
    )
    crash_agent = _DictStrictAgent(sig_cls)
    crash_agent.prog.predict.signature = crash_agent.prog.predict.signature.with_instructions(
        "Extract compounds.\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n- CRASH_VA2"
    )
    _, _, crash_fields, _, _ = dist_crash._evaluate_split(crash_agent, valset)
    assert crash_fields["value"] == pytest.approx(0.5)

    # 3. Accepted patch updating only `value` must NOT leak `compound_id` description
    class _PatchOneFieldStudent(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            instr = self.prog.predict.signature.instructions
            if "FIX_VALUE_ONLY" in instr:
                cid = "2a" if "va1" in document_text else ("3a" if "va2" in document_text else "1a")
                val = "16" if "va1" in document_text else ("32" if "va2" in document_text else "8")
                return dspy.Prediction(
                    extracted_data=out_cls(records=[rec_cls(compound_id=cid, value=val)])
                )
            return dspy.Prediction(extracted_data=out_cls(records=[]))

    dist_one = ErrorDrivenDistiller(
        metric=_RealMetric(),
        proposer_fn=lambda *_a: StudentDistillationPatch(
            global_rules_add=["FIX_VALUE_ONLY"],
            field_description_updates={"value": "Patched value description"},
        ),
        config=DistillationConfig(max_iterations=1, min_improvement=0.05),
        schema_config=schema_cfg,
    )
    best_one, res_one = dist_one.distill(
        student_agent=_PatchOneFieldStudent(sig_cls), trainset=trainset, valset=valset
    )
    assert res_one.accepted_iterations == 1
    assert best_one.distilled_field_descriptions == {"value": "Patched value description"}
    assert "compound_id" not in best_one.distilled_field_descriptions


# ---------------------------------------------------------------------------
# Fix Batch 6 (BUG-026, BUG-027, BUG-028)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_batch6_bug026_universal_extractor_get_or_create_graph_with_real_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.e2e_offline.conftest import build_isolated_config_dir

    cfg_dir = build_isolated_config_dir(tmp_path)
    ing_dir = tmp_path / "data" / "interim" / "ingestion"
    pdf_dir = tmp_path / "data" / "raw" / "pdf"

    class _Sig(dspy.Signature):
        """Extract records."""

        document_text: str = dspy.InputField()
        extracted_data: _T5Out = dspy.OutputField()

    fake_chat = FakeChatModel(
        structured_responses=[
            _T5Out(records=[_T5Rec(record_id="R1", entity_label="A", value="42")])
        ]
    )
    monkeypatch.setattr(
        "ae.extraction.client.create_chat_model",
        lambda *_a, **_kw: fake_chat,
    )

    extractor = UniversalExtractor(
        signature_class=_Sig,
        config_path=cfg_dir,
        ingestion_dir=ing_dir,
        pdf_dir=pdf_dir,
    )
    graph = extractor._get_or_create_graph()
    assert graph is not None
    assert isinstance(graph, ExtractionGraph)
    assert extractor._client is not None
    assert extractor._client.ingestion_dir == ing_dir
    assert extractor._client.pdf_dir == pdf_dir

    pred = extractor.forward("<!-- document_id: doc_b6 -->\n\nPlain text.")
    assert len(fake_chat.calls) == 1
    assert [r.record_id for r in pred.extracted_data.records] == ["R1"]


@pytest.mark.unit
def test_batch6_bug027_manifest_batching_circuit_breaker_ceiling_and_partial_recovery(
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from ae.core.llm.circuit_breaker import CircuitBreakerError
    from ae.extraction.graph import EntityManifest

    # 1. CircuitBreakerError in _extract_entity_manifest must propagate (not fall back)
    class _ManifestBreakerOnlyModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, _messages: Any) -> Any:
            if self.schema is EntityManifest:
                raise CircuitBreakerError("breaker open on manifest")
            return _T5Out(records=[])

    llm_cb1 = MagicMock()
    llm_cb1.with_structured_output.side_effect = lambda s: _ManifestBreakerOnlyModel(s)
    graph_cb1 = ExtractionGraph(
        llm=llm_cb1,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_cb1",
        max_tool_iterations=0,
        manifest_first_batching=True,
        manifest_batch_size=2,
        max_retries=0,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    with pytest.raises(CircuitBreakerError):
        graph_cb1.run("Doc 1.", doc_id="doc_cb1")

    # 2. CircuitBreakerError on chunk 2 must propagate (not return partial records)
    class _Chunk2BreakerModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            if self.schema is EntityManifest:
                return EntityManifest(entities=["E1", "E2"])
            txt = str(messages[-1].content)
            if "[E1]" in txt:
                return _T5Out(records=[_T5Rec(record_id="R1", entity_label="E1", value="1")])
            raise CircuitBreakerError("breaker open on chunk 2")

    llm_cb2 = MagicMock()
    llm_cb2.with_structured_output.side_effect = lambda s: _Chunk2BreakerModel(s)
    graph_cb2 = ExtractionGraph(
        llm=llm_cb2,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_cb2",
        max_tool_iterations=0,
        manifest_first_batching=True,
        manifest_batch_size=1,
        max_retries=0,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    with pytest.raises(CircuitBreakerError):
        graph_cb2.run("Doc 2.", doc_id="doc_cb2")

    # 3. max_structured_output_batches caps manifest chunks
    class _ManyEntitiesModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            if self.schema is EntityManifest:
                return EntityManifest(entities=["E1", "E2", "E3", "E4", "E5", "E6"])
            txt = str(messages[-1].content)
            for idx in range(1, 7):
                if f"[E{idx}]" in txt:
                    return _T5Out(
                        records=[
                            _T5Rec(record_id=f"R{idx}", entity_label=f"E{idx}", value=str(idx))
                        ]
                    )
            return _T5Out(records=[])

    llm_ceil = MagicMock()
    llm_ceil.with_structured_output.side_effect = lambda s: _ManyEntitiesModel(s)
    graph_ceil = ExtractionGraph(
        llm=llm_ceil,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_ceil",
        max_tool_iterations=0,
        manifest_first_batching=True,
        manifest_batch_size=1,
        max_structured_output_batches=3,
        max_retries=0,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    out_ceil = graph_ceil.run("Doc 3.", doc_id="doc_ceil")
    assert [r.record_id for r in out_ceil["extracted_data"].records] == ["R1", "R2", "R3"]

    # 4. Non-breaker failure on chunk > 1 preserves accumulated records from chunk 1
    class _Chunk2FailModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            if self.schema is EntityManifest:
                return EntityManifest(entities=["E1", "E2"])
            txt = str(messages[-1].content)
            if "[E1]" in txt:
                return _T5Out(records=[_T5Rec(record_id="R1", entity_label="E1", value="1")])
            raise ValueError("Non-retryable chunk 2 failure")

    llm_part = MagicMock()
    llm_part.with_structured_output.side_effect = lambda s: _Chunk2FailModel(s)
    graph_part = ExtractionGraph(
        llm=llm_part,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_part",
        max_tool_iterations=0,
        manifest_first_batching=True,
        manifest_batch_size=1,
        max_retries=0,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    out_part = graph_part.run("Doc 4.", doc_id="doc_part")
    assert [r.record_id for r in out_part["extracted_data"].records] == ["R1"]


@pytest.mark.unit
def test_batch6_bug028_failing_domain_tool_retry_limit_prevents_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_name = "always_fail_batch6_tool"
    invocations = 0

    @tool(tool_name)
    def _always_fail_tool(query: str) -> str:
        """Always fail completely."""
        nonlocal invocations
        invocations += 1
        return json.dumps({"assembled": [], "errors": [f"failed:{query}"]})

    monkeypatch.setitem(
        DEFAULT_TOOL_REGISTRY._providers,
        tool_name,
        RegisteredToolProvider(
            name=tool_name,
            build_tool=lambda **_: _always_fail_tool,
            is_applicable=lambda _doc: True,
            policy_hint="Call always_fail_batch6_tool.",
            auto_remind=True,
        ),
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": f"tc_{i}", "name": tool_name, "args": {"query": "same"}}],
            )
            for i in range(1, 10)
        ],
        structured_responses=[_T5Out(records=[_T5Rec(record_id="R1", value="fallback")])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=_T5Out,
        ingestion_dir=tmp_path / "ing_loop",
        tools=[tool_name],
        max_tool_iterations=8,
        max_visual_attempts=2,
        enable_sanity_checks=False,
    )
    state = graph.run("Doc triggering always_fail_batch6_tool.", doc_id="doc_loop")
    assert invocations <= 2
    assert state["tool_iterations"] <= 2
    tool_msgs = [str(m.content) for m in state["messages"] if getattr(m, "type", "") == "tool"]
    assert any("reached retry limit with identical arguments" in msg for msg in tool_msgs)
    assert [r.record_id for r in state["extracted_data"].records] == ["R1"]


@pytest.mark.unit
def test_batch11_adversarial_concurrent_doc_md_writes_service_and_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures

    import ae.ingestion.service as svc_mod
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.ingestion.parsers.gemini.schemas import (
        Manifest,
        ManifestVisual,
        PageLocalization,
        TableParseResult,
        VisualBox,
        VisualDecomposition,
    )
    from ae.ingestion.service import VisualParsingService
    from tests.unit.e2e_offline.conftest import build_synthetic_pdf

    ing_dir = tmp_path / "ing_conc"
    pdf_dir = tmp_path / "pdfs_conc"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    build_synthetic_pdf(pdf_dir / "doc_conc.pdf", ["Page 1"])

    art = ArtifactManager("doc_conc", base_dir=ing_dir)
    initial_md = (
        "<!-- document_id: doc_conc -->\n\n"
        '<visual id="T1" type="table">Table 1</visual>\n\n'
        '<visual id="T2" type="table">Table 2</visual>\n'
    )
    art.save_text(art.document_md_path, initial_md)
    art.save_json(
        art.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(id="T1", type="table", pages=[1]),
                ManifestVisual(id="T2", type="table", pages=[1]),
            ]
        ),
    )
    art.save_json(
        art.page_bboxes_path(1),
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="T1", box_2d=[50, 50, 450, 450], found=True),
                VisualBox(id="T2", box_2d=[500, 50, 950, 450], found=True),
            ],
        ),
    )
    for vid in ("T1", "T2"):
        art.save_json(
            art.decompositions_dir / f"{vid}.json",
            VisualDecomposition(mode="single", single_type="table"),
        )
        crop = art.crops_dir / f"{vid}__p1.png"
        crop.parent.mkdir(parents=True, exist_ok=True)
        crop.write_bytes(b"png")

    def _fake_parse_single(cli: Any, mv: ManifestVisual, *a: Any, **k: Any) -> TableParseResult:
        import time

        time.sleep(0.03)
        return TableParseResult(status="success", content=f"| Col |\n| VAL_{mv.id} |")

    monkeypatch.setattr(svc_mod, "parse_single_visual", _fake_parse_single)

    cfg = IngestionConfig(ingestion_dir=ing_dir)
    _seed_valid_stage34_metas(art, cfg)
    svc = VisualParsingService(
        config=cfg,
        ingestion_dir=ing_dir,
        pdf_dir=pdf_dir,
    )
    import contextlib
    svc._client = SimpleNamespace(
        get_all_stage_usage=lambda **k: {},
        get_scope_counters=lambda **k: {},
        doc_scope=lambda *a, **k: contextlib.nullcontext(),
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(svc.parse_visuals, "doc_conc", ["T1"])
        f2 = ex.submit(svc.parse_visuals, "doc_conc", ["T2"])
        f1.result()
        f2.result()

    final_md = art.document_md_path.read_text(encoding="utf-8")
    assert "VAL_T1" in final_md
    assert "VAL_T2" in final_md


@pytest.mark.unit
def test_batch11_adversarial_mid_write_crash_preserves_critical_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from ae.core.evaluation.hitl_audit import save_blind_audit_queue
    from ae.core.evaluation.runner import _write_report_outputs
    from ae.core.storage.extractions import ExtractionRepository
    from ae.syntactic_optimization.mipro import CheckpointingMIPROv2

    # Seed valid prior files across contours A, C, E, F
    schema_p = tmp_path / "schema.yaml"
    schema_cfg = SchemaConfig(
        name="crash_test",
        fields={"cid": FieldSpec(type=str, required=True)},
        compare_fields=["cid"],
    )
    save_schema_to_yaml(schema_cfg, schema_p)
    schema_before = schema_p.read_text(encoding="utf-8")

    ext_p = tmp_path / "ext" / "doc1.json"
    ext_repo = ExtractionRepository()
    ext_repo.save([_T5Rec(record_id="R1", value="ok")], ext_p)
    ext_before = ext_p.read_text(encoding="utf-8")

    q_p = tmp_path / "audit_queue.json"
    k_p = tmp_path / "audit_queue.key.json"
    save_blind_audit_queue(
        {"schema_version": 1, "items": [{"id": "a1"}], "key_map": {"a1": "x"}}, q_p
    )
    q_before = q_p.read_text(encoding="utf-8")
    k_before = k_p.read_text(encoding="utf-8")

    rep_p = tmp_path / "report.json"
    md_p = tmp_path / "report.md"
    _write_report_outputs({"summary": {"f1": 0.9}, "per_field": {}}, rep_p, md_p)
    rep_before = rep_p.read_text(encoding="utf-8")

    ckpt_dir = tmp_path / "ckpt"
    ckpt_p = ckpt_dir / "task_checkpoint.json"
    mipro = CheckpointingMIPROv2.__new__(CheckpointingMIPROv2)
    mipro.task_name = "task"
    mipro.checkpoint_dir = ckpt_dir
    mipro._save_checkpoint(SimpleNamespace(dump_state=lambda: {"v": 1}), 0.5)
    ckpt_before = ckpt_p.read_text(encoding="utf-8")

    # Simulate os.replace crash for all targets
    def _crash_replace(src: Any, dst: Any) -> None:
        raise RuntimeError("Simulated SIGTERM mid-write")

    monkeypatch.setattr(os, "replace", _crash_replace)

    with pytest.raises(RuntimeError):
        save_schema_to_yaml(schema_cfg, schema_p)
    with pytest.raises(Exception):
        ext_repo.save([_T5Rec(record_id="R2", value="corrupt")], ext_p)
    with pytest.raises(RuntimeError):
        save_blind_audit_queue({"schema_version": 1, "items": [{"id": "a2"}], "key_map": {}}, q_p)
    with pytest.raises(RuntimeError):
        _write_report_outputs({"summary": {"f1": 0.1}, "per_field": {}}, rep_p, None)
    # _save_checkpoint logs errors instead of raising, so check file untouched
    mipro._save_checkpoint(SimpleNamespace(dump_state=lambda: {"v": 999}), 0.99)

    assert schema_p.read_text(encoding="utf-8") == schema_before
    assert ext_p.read_text(encoding="utf-8") == ext_before
    assert q_p.read_text(encoding="utf-8") == q_before
    assert k_p.read_text(encoding="utf-8") == k_before
    assert rep_p.read_text(encoding="utf-8") == rep_before
    assert ckpt_p.read_text(encoding="utf-8") == ckpt_before
    assert list(tmp_path.rglob("*.tmp")) == []


@pytest.mark.unit
def test_batch12_bug048_adversarial_thread_safety_rate_limiter_context_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-048: concurrent RateLimiter slot reservation, per-thread _reasoning_details, locked "
        "_shared_cost/_history, COW log context."
    )
    import concurrent.futures
    import contextvars
    import json
    import threading
    import time
    from unittest.mock import patch

    from pydantic import SecretStr

    from ae.core.config.llm_settings import ApiConfig, LLMInstanceConfig
    from ae.core.llm.history_logger import (
        LLMHistoryRecorder,
        extraction_log_context,
        get_extraction_log_context,
        save_history,
        update_extraction_log_context,
    )
    from ae.core.llm.provider import (
        _PROVIDER_RATE_LIMITERS,
        OpenRouterLM,
        RateLimiter,
        _get_provider_rate_limiter,
    )

    # 1. RateLimiter slot reservation prevents N-thread burst at t=0
    limiter = RateLimiter(0.05)
    timestamps: list[float] = []
    ts_lock = threading.Lock()

    def _hit() -> None:
        limiter.wait()
        with ts_lock:
            timestamps.append(time.monotonic())

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_hit) for _ in range(5)]
        for f in futs:
            f.result()

    timestamps.sort()
    assert len(timestamps) == 5
    # With 5 hits at 0.05s delay, span from first to last must be >= ~0.16s (4 * 0.05 = 0.20s minus
    # timer slack)
    assert (timestamps[-1] - timestamps[0]) >= 0.15

    # _PROVIDER_RATE_LIMITERS uses 2-tuple (base_url, model) without duplicating limiters when delay
    # varies
    test_url = "https://example.invalid/bug048/v1/chat/completions"
    _PROVIDER_RATE_LIMITERS.pop((test_url, "m1"), None)
    r1 = _get_provider_rate_limiter(test_url, 0.1, model="m1")
    r2 = _get_provider_rate_limiter(test_url, 0.2, model="m1")
    assert r1 is r2
    assert all(isinstance(k, tuple) and len(k) == 2 for k in _PROVIDER_RATE_LIMITERS.keys())
    _PROVIDER_RATE_LIMITERS.pop((test_url, "m1"), None)

    # 2. Concurrent OpenRouterLM: isolated _reasoning_details, locked _shared_cost and _history
    cfg = LLMInstanceConfig(
        provider="api",
        model="gemini-3.8-flash",
        timeout=30,
        max_retries=1,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=1.0,
        enable_cache=False,
        input_price_per_1m=1.0,
        output_price_per_1m=1.0,
        api=ApiConfig(max_tokens=128, api_key=SecretStr("sk-test")),
    )
    lm = OpenRouterLM(cfg, circuit_breaker=None)

    class _FakeORResp:
        def __init__(self, tag: str) -> None:
            self.status_code = 200
            self.tag = tag

        def __enter__(self) -> "_FakeORResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": f"reply-{self.tag}",
                            "reasoning_details": [{"id": self.tag}],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
            }

    seen_second_turn_details: dict[str, Any] = {}
    barrier = threading.Barrier(4)

    def _fake_post(
        url: str, json: dict[str, Any], headers: dict[str, str], timeout: Any
    ) -> _FakeORResp:
        msgs = json["messages"]
        tag = msgs[0]["content"]
        if len(msgs) > 1:
            seen_second_turn_details[tag] = msgs[1].get("reasoning_details")
        return _FakeORResp(tag)

    def _worker(tag: str) -> None:
        with patch("ae.core.llm.provider.requests.post", side_effect=_fake_post):
            lm([{"role": "user", "content": tag}])
            barrier.wait()
            # Second turn must receive THIS thread's reasoning_details, never another thread's
            lm(
                [
                    {"role": "user", "content": tag},
                    {"role": "assistant", "content": f"reply-{tag}"},
                ]
            )

    with patch("ae.core.llm.provider.requests.post", side_effect=_fake_post):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_worker, f"t{i}") for i in range(4)]
            for f in futs:
                f.result()

    assert len(lm.history) == 8
    # 8 calls * (1000*1 + 1000*1)/1e6 = 8 * 0.002 = 0.016
    assert lm.cumulative_cost == pytest.approx(0.016)
    for i in range(4):
        tag = f"t{i}"
        assert seen_second_turn_details[tag] == [{"id": tag}]

    # 3. Copy-on-write update_extraction_log_context with copy_context() across threads
    branch_results: dict[str, dict[str, Any]] = {}
    cow_barrier = threading.Barrier(2)

    def _ctx_branch(name: str) -> None:
        update_extraction_log_context(node=name)
        cow_barrier.wait()
        branch_results[name] = get_extraction_log_context()

    with extraction_log_context(doc_id="parent_doc", stage="root"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(contextvars.copy_context().run, _ctx_branch, "branch_A")
            f2 = ex.submit(contextvars.copy_context().run, _ctx_branch, "branch_B")
            f1.result()
            f2.result()
        assert get_extraction_log_context().get("node") is None

    assert branch_results["branch_A"]["node"] == "branch_A"
    assert branch_results["branch_B"]["node"] == "branch_B"

    # 4. Concurrent LLMHistoryRecorder.save_json / save_history on same output_path
    rec = LLMHistoryRecorder()
    rec.record({"model": "m", "doc_id": "d1", "outputs": ["ok"]})
    hist_path = tmp_path / "concurrent_history.json"

    def _save_worker(idx: int) -> None:
        if idx % 2 == 0:
            rec.save_json(hist_path)
        else:
            save_history(lm, hist_path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_save_worker, i) for i in range(12)]
        for f in futs:
            f.result()

    loaded = json.loads(hist_path.read_text(encoding="utf-8"))
    assert isinstance(loaded, list) and len(loaded) >= 1
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.unit
def test_batch12_bug050_adversarial_simpleeval_bitwise_shift_dos() -> None:
    """BUG-050: bitwise shift/op expressions like '1 << 10**6' must be rejected before DoS."""
    pytest.importorskip("simpleeval")
    from ae.core.schema.quantity_validators import (
        evaluate_compute_expression,
        validate_compute_expression,
        validate_compute_syntax,
        validate_record_compute_validators,
    )

    for expr in (
        "1 << 100000000",
        "1 << 5000",
        "1 << (10 ** 6)",
        "1024 >> 2",
        "1 | 2",
        "1 & 2",
        "1 ^ 2",
        "~1",
    ):
        err = validate_compute_syntax(expr)
        assert err is not None, f"Expected syntax rejection for {expr!r}"
        with pytest.raises(ValueError):
            evaluate_compute_expression(expr, {})
        res = validate_compute_expression(1, expression=f"({expr}) > 0", record={"x": 1})
        assert res.valid is False
        rec_res = validate_record_compute_validators(
            {"x": 1}, [{"name": "compute_validators", "expression": f"({expr}) > 0"}]
        )
        assert rec_res[0].valid is False


# ---------------------------------------------------------------------------
# Fix Batch 14 (BUG-061, BUG-062, BUG-065)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_batch14_bug065_adversarial_timeout_semaphore_and_concurrent_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-065: timed-out daemon worker must keep semaphore held until exit; ensure_java_in_path "
        "is thread-safe."
    )
    import concurrent.futures
    import os
    import sys
    import threading
    import time
    import types
    from collections import OrderedDict

    from ae.core.schema.domain_tools.opsin_runner import (
        ensure_java_in_path,
        resolve_names_via_py2opsin,
    )

    # 1. Semaphore(1) must NOT allow a second call into py2opsin while timed-out worker is still
    # running
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    def _blocking_py2opsin(names: list[str], **_kw: Any) -> list[str]:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            if names == ["slow_mol"]:
                first_entered.set()
                release_first.wait(timeout=2.0)
            return ["CCO" for _ in names]
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setitem(
        sys.modules,
        "py2opsin",
        types.SimpleNamespace(py2opsin=_blocking_py2opsin),
    )

    sem = threading.Semaphore(1)
    cache: OrderedDict[Any, Any] = OrderedDict()
    cache_lock = threading.Lock()

    out1 = resolve_names_via_py2opsin(
        [("slow_mol", "slow_mol")],
        cache=cache,
        cache_lock=cache_lock,
        max_cache_size=16,
        timeout_s=0.04,
        semaphore=sem,
        ensure_java_fn=lambda: "/fake/java",
    )
    assert first_entered.is_set()
    assert "slow_mol" in out1.io_errors
    assert "timed out" in out1.io_errors["slow_mol"].lower()

    second_done = threading.Event()
    out2_holder: list[Any] = []

    def _second_call() -> None:
        res = resolve_names_via_py2opsin(
            [("fast_mol", "fast_mol")],
            cache=cache,
            cache_lock=cache_lock,
            max_cache_size=16,
            timeout_s=1.0,
            semaphore=sem,
            ensure_java_fn=lambda: "/fake/java",
        )
        out2_holder.append(res)
        second_done.set()

    t2 = threading.Thread(target=_second_call, daemon=True)
    t2.start()
    time.sleep(0.08)
    # While first worker is still blocked, second call MUST still be waiting on semaphore
    assert not second_done.is_set()
    assert max_active == 1

    release_first.set()
    t2.join(timeout=2.0)
    assert second_done.is_set()
    assert max_active == 1
    assert out2_holder[0].fresh_results == {"fast_mol": "CCO"}

    # 2. Concurrent ensure_java_in_path must not duplicate bin_dir in PATH
    fake_home = tmp_path / "home"
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    java_bin = bin_dir / "java"
    java_bin.write_text("#!/bin/sh\necho java\n", encoding="utf-8")
    java_bin.chmod(0o755)

    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def _which_from_env(cmd: str) -> str | None:
        if cmd != "java":
            return None
        for part in os.environ.get("PATH", "").split(os.pathsep):
            cand = Path(part) / "java"
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        found = list(
            pool.map(
                lambda _: ensure_java_in_path(which_fn=_which_from_env, home_fn=lambda: fake_home),
                range(8),
            )
        )
    assert all(p == str(java_bin) for p in found)
    path_parts = os.environ["PATH"].split(os.pathsep)
    assert path_parts.count(str(bin_dir)) == 1


# ============================================================================
# Fix Batch 17: BUG-080, BUG-081
# ============================================================================


@pytest.mark.unit
def test_batch17_bug080_deterministic_contradiction_unlocks_locked_sections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-080: Deterministic _detect_prompt_contradictions must unlock conflicting "
        "locked_sections."
    )
    from ae.semantic_optimization.models import (
        ColumnInstructions,
        GeneralizedColumnsOutput,
        GeneralizedRowsOutput,
        PromptContradictionAuditOutput,
        RowInstructions,
    )

    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={
            "record_id": {"type": "str", "required": False},
            "target_type": {"type": "str", "required": False},
            "value": {"type": "str", "required": False},
        },
        rows_by_doc={
            "doc_01": [{"record_id": "R1", "target_type": "MIC", "value": "10"}],
            "doc_02": [{"record_id": "R2", "target_type": "MIC", "value": "20"}],
        },
        harmonize_prompt=True,
        infer_schema_constraints=False,
    )
    ctx = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ["record_id", "target_type", "value"])

    # Seed iter_1 with TARGET_TYPE contradicting RECORD SELECTION ('Exclude prose' vs 'Include
    # prose')
    # and RECORD_ID without contradictions.
    iter1_gen = ctx.artifacts.get_phase_dir("generalization", iteration=1)
    (iter1_gen / "columns").mkdir(parents=True, exist_ok=True)
    (iter1_gen / "rows.json").write_text(
        GeneralizedRowsOutput(
            Row_Instantiation_Trigger_generalized="Per entry",
            Instructions=RowInstructions(
                Row_Inclusion_Instructions=["Include table and prose records."]
            ),
        ).model_dump_json(),
        encoding="utf-8",
    )
    (iter1_gen / "columns" / "target_type.json").write_text(
        GeneralizedColumnsOutput(
            Semantic_Core_generalized="Assay type",
            Instructions=ColumnInstructions(
                Column_Inclusion_Instructions=["Extract assay type."],
                Column_Exclusion_Instructions=["Exclude narrative prose."],
            ),
        ).model_dump_json(),
        encoding="utf-8",
    )
    (iter1_gen / "columns" / "record_id.json").write_text(
        GeneralizedColumnsOutput(
            Semantic_Core_generalized="Record ID",
            Instructions=ColumnInstructions(Column_Inclusion_Instructions=["Extract record ID."]),
        ).model_dump_json(),
        encoding="utf-8",
    )
    (iter1_gen / "columns" / "value.json").write_text(
        GeneralizedColumnsOutput(
            Semantic_Core_generalized="Value",
            Instructions=ColumnInstructions(Column_Inclusion_Instructions=["Extract value."]),
        ).model_dump_json(),
        encoding="utf-8",
    )
    (iter1_gen / "candidate_prompt.txt").write_text(
        "Preamble\n\n---\n\n"
        "RECORD SELECTION\n"
        "\n"
        "Include ONLY records satisfying:\n"
        "- Include table and prose records.\n"
        "\n"
        "---\n"
        "\n"
        "RECORD_ID\n\nInclude:\n- Extract record ID.\n\n---\n\n"
        "TARGET_TYPE\n"
        "\n"
        "Include:\n"
        "- Extract assay type.\n"
        "\n"
        "DO NOT extract:\n"
        "- Exclude narrative prose.\n"
        "\n"
        "---\n"
        "\n"
        "VALUE\n\nInclude:\n- Extract value.\n",
        encoding="utf-8",
    )

    ctx.current_iteration = 2
    captured_harm_kwargs: Dict[str, str] = {}

    routes = _default_semopt_routes(["record_id", "target_type", "value"])

    # Case 1: PromptContradictionAudit raises -> deterministic fallback must unlock TARGET_TYPE
    # while RECORD_ID stays locked
    def _audit_fail(**_kw: Any) -> Any:
        raise RuntimeError("Audit unavailable")

    def _harm(**kw: Any) -> Any:
        captured_harm_kwargs.update({k: str(v) for k, v in kw.items()})
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                patches=[
                    PromptSectionPatch(
                        section="TARGET_TYPE",
                        content=(
                            "TARGET_TYPE\n"
                            "\n"
                            "Include:\n"
                            "- Extract assay type from tables and prose."
                        ),
                    )
                ]
            )
        )

    from ae.semantic_optimization.signatures import PromptContradictionAudit
    from tests.unit.e2e_offline.conftest import make_dspy_predict_router

    routes[PromptContradictionAudit] = _audit_fail
    routes[PromptHarmonization] = _harm

    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))
    run_generalization(ctx, changed_scopes={"column:value"})

    assert "TARGET_TYPE" in captured_harm_kwargs["draft_prompt"]
    assert "Sections unchanged since iter_1: RECORD_ID" in captured_harm_kwargs["expert_rulings"]
    assert (
        "TARGET_TYPE"
        not in captured_harm_kwargs["expert_rulings"].split("Sections unchanged since iter_1:")[1]
    )
    out_text = ctx.generated_prompt_path.read_text(encoding="utf-8")
    assert "Extract assay type from tables and prose." in out_text
    assert "Exclude narrative prose." not in out_text

    # Case 2: PromptContradictionAudit succeeds but returns empty list -> deterministic audit still
    # unlocks TARGET_TYPE
    captured_harm_kwargs.clear()
    ctx.resume = False
    ctx.artifacts.resume = False
    routes[PromptContradictionAudit] = lambda **_kw: SimpleNamespace(
        audit=PromptContradictionAuditOutput(contradictions=[])
    )
    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))
    run_generalization(ctx, changed_scopes={"column:value"})
    assert "TARGET_TYPE" in captured_harm_kwargs["draft_prompt"]
    assert "Extract assay type from tables and prose." in ctx.generated_prompt_path.read_text(
        encoding="utf-8"
    )


@pytest.mark.unit
def test_batch17_bug081_prompt_harmonization_markdown_table_canonical_headers_and_preamble(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-081: Preserve Markdown tables with '---', canonicalize patch headers, and protect "
        "PREAMBLE."
    )
    from ae.semantic_optimization.models import ExpertRuling
    from ae.semantic_optimization.signatures import PromptContradictionAudit
    from tests.unit.e2e_offline.conftest import make_dspy_predict_router

    baseline_with_table = (
        "You are an exact scientific extraction system.\n\n"
        "---\n\n"
        "CRITICAL EXTRACTION POLICY\n\n"
        "Follow this unit conversion table:\n"
        "| Raw | Norm |\n"
        "| --- | --- |\n"
        "| uM | uM |\n\n"
        "---\n\n"
        "RECORD SELECTION\n\nInclude:\n- All records.\n\n"
        "---\n\n"
        "VALUE\n\nInclude:\n- Numeric value.\n\n"
        "---\n\n"
        "REASONING STYLE: STRICTLY CONCISE\n\nKeep reasoning under 3 bullets.\n"
    )

    # 1. parse_prompt_sections must NOT split on '| --- | --- |'
    direct_secs = parse_prompt_sections(baseline_with_table, known_upper_fields={"VALUE"})
    assert [k for k, _ in direct_secs] == [
        "PREAMBLE",
        "CRITICAL EXTRACTION POLICY",
        "RECORD SELECTION",
        "VALUE",
        "REASONING STYLE",
    ]
    assert "| --- | --- |" in dict(direct_secs)["CRITICAL EXTRACTION POLICY"]

    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={"value": {"type": "str", "required": False}},
        rows_by_doc={"doc_01": [{"value": "10"}], "doc_02": [{"value": "20"}]},
        baseline_text=baseline_with_table,
        harmonize_prompt=True,
        infer_schema_constraints=False,
    )
    ctx = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ["value"])
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r1",
            scope="all",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="ADD_CONDITION",
            decision_text="Preserve source unit symbols.",
        )
    )

    routes = _default_semopt_routes(["value"])
    routes[PromptContradictionAudit] = lambda **_kw: SimpleNamespace(
        audit=SimpleNamespace(contradictions=[])
    )
    routes[PromptHarmonization] = lambda **_kw: SimpleNamespace(
        harmonization=PromptHarmonizationOutput(
            patches=[
                PromptSectionPatch(
                    section="EXPERT RULINGS AND AUTHORITATIVE DECISIONS (HARD CONSTRAINTS)",
                    content=(
                        "EXPERT RULINGS AND AUTHORITATIVE DECISIONS (HARD CONSTRAINTS)\n"
                        "\n"
                        "- Updated ruling."
                    ),
                ),
                PromptSectionPatch(
                    section="EXPERIMENT SELECTION",
                    content=(
                        "RECORD SELECTION\n"
                        "\n"
                        "Include ONLY records satisfying:\n"
                        "- Harmonized experiment rows."
                    ),
                ),
                PromptSectionPatch(
                    section="REASONING STYLE: STRICTLY CONCISE",
                    content="REASONING STYLE: STRICTLY CONCISE\n\nConcise updated reasoning.",
                ),
            ],
            # Partial harmonized_prompt starting with CRITICAL EXTRACTION POLICY must NOT overwrite
            # PREAMBLE!
            harmonized_prompt=(
                "CRITICAL EXTRACTION POLICY\n\n"
                "Updated policy with table:\n"
                "| Raw | Norm |\n"
                "| --- | --- |\n"
                "| mg/L | ug/mL |"
            ),
        )
    )
    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))

    run_generalization(ctx)

    out = ctx.generated_prompt_path.read_text(encoding="utf-8")
    out_secs = parse_prompt_sections(out, known_upper_fields={"VALUE"})
    out_keys = [k for k, _ in out_secs]
    out_map = dict(out_secs)

    # No duplicate canonical sections and no '|' garbage section
    assert "|" not in out_keys
    assert out_keys.count("PREAMBLE") == 1
    assert out_keys.count("CRITICAL EXTRACTION POLICY") == 1
    assert out_keys.count("EXPERT RULINGS") == 1
    assert out_keys.count("RECORD SELECTION") == 1
    assert out_keys.count("REASONING STYLE") == 1

    # PREAMBLE preserved intact; CRITICAL EXTRACTION POLICY updated with Markdown table intact
    assert "You are an exact scientific extraction system." in out_map["PREAMBLE"]
    assert "Updated policy with table:" in out_map["CRITICAL EXTRACTION POLICY"]
    assert "| --- | --- |" in out_map["CRITICAL EXTRACTION POLICY"]
    assert "Updated ruling." in out_map["EXPERT RULINGS"]
    assert "Harmonized experiment rows." in out_map["RECORD SELECTION"]
    assert "Concise updated reasoning." in out_map["REASONING STYLE"]


@pytest.mark.unit
def test_batch19_bug094_gt_sync_bytewise_test_invariance_bom_quotes_and_case_insensitive_test(
    tmp_path: Path,
) -> None:
    (
        "BUG-094: sync_interim_gt_splits preserves BOM/quoted test rows bytewise,"
        " handles uppercase TEST, and rejects test in sync_splits or overlap."
    )
    from ae.core.evaluation.gt_sync import sync_interim_gt_splits

    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["doc_tr"], "val": ["doc_va"], "TEST": ["doc_te", "doc_te2"]}),
        encoding="utf-8",
    )

    raw_gt = tmp_path / "raw_gt.csv"
    raw_gt.write_bytes(
        b"\xef\xbb\xbfpdf,note,val\r\n"
        b"doc_tr,new_train,10\r\n"
        b"doc_va,new_val,20\r\n"
        b"doc_te,LEAKED,999\r\n"
    )

    test_row_1 = b'"doc_te","KEEP,quoted","1,2"\r\n'
    test_row_2 = b'"doc_te2","line1\nline2","KEEP"\r\n'
    interim_header = b'\xef\xbb\xbf"pdf","note","val"\r\n'
    interim_gt = tmp_path / "interim_gt.csv"
    interim_gt.write_bytes(
        interim_header
        + b"doc_tr,old_train,1\r\n"
        + test_row_1
        + b"doc_va,old_val,2\r\n"
        + test_row_2
    )

    res = sync_interim_gt_splits(raw_gt, interim_gt, splits_path)
    assert res["updated"] is True
    assert res["test_rows_count"] == 2

    out_bytes = interim_gt.read_bytes()
    assert out_bytes.startswith(b"\xef\xbb\xbf")
    assert interim_header in out_bytes
    assert test_row_1 in out_bytes
    assert test_row_2 in out_bytes
    assert b"new_train" in out_bytes
    assert b"new_val" in out_bytes
    assert b"LEAKED" not in out_bytes

    # Explicit 'test'/'TEST' in sync_splits must raise ValueError immediately
    with pytest.raises(ValueError, match="test"):
        sync_interim_gt_splits(raw_gt, interim_gt, splits_path, sync_splits=("train", "TEST"))

    # Overlap with uppercase 'TEST' must raise RuntimeError even if values happen to match
    overlap_splits = tmp_path / "overlap_splits.json"
    overlap_splits.write_text(
        json.dumps({"train": ["doc_tr", "doc_te"], "TEST": ["doc_te"]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="invariant violated"):
        sync_interim_gt_splits(raw_gt, interim_gt, overlap_splits)





