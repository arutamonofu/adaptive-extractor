"""Tier 2 E2E Offline Boundary, Corner, Limit & Error-Rejection Tests (F1–F26).

Covers >= 5 boundary/corner/error-rejection cases per feature across all 26 features
(F1–F26) using 100% offline stubs, synthetic datasets/PDFs, and isolated tmp_path configs.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import dspy
import pandas as pd
import pytest
import yaml
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field, ValidationError

from ae.core.config.optimization_settings import (
    ExecutionConfig,
    MoleculeValidationConfig,
    SemanticOptimizationExecutionConfig,
)
from ae.core.config.paths_settings import PathsConfig
from ae.core.config.settings import Settings
from ae.core.evaluation.gt_sync import sync_interim_gt_splits
from ae.core.evaluation.matcher import RecordMatcher
from ae.core.evaluation.metrics import TaskMetric
from ae.core.evaluation.runner import evaluate_extractions
from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.core.schema.domain_tools.chemistry import (
    is_iupac_applicable,
    is_markush_applicable,
    resolve_iupac_batch,
)
from ae.core.schema.domain_validators.chemistry import (
    compare_smiles_values,
    validate_smiles,
)
from ae.core.schema.dynamic_models import (
    _get_python_type,
    create_all_models,
)
from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml
from ae.core.schema.quantity_validators import (
    _parse_decimal_number,
    parse_numeric_quantity,
    validate_numeric_quantity,
)
from ae.extraction.graph import ExtractionGraph
from ae.extraction.sanity import (
    StructuredOutputSanityError,
    validate_structured_output_sanity,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.schemas import (
    ChemicalEntity,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PageLocalization,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.service import VisualParsingService
from ae.semantic_optimization.context import RunContext
from ae.semantic_optimization.graph import SemanticOptimizationGraph
from ae.semantic_optimization.hitl import (
    InteractiveConflictResolver,
    RulingsStore,
    _conflict_topics_overlap,
)
from ae.semantic_optimization.models import (
    ColumnInstructions,
    ConsolidatedColumnsOutput,
    ConsolidatedRowsOutput,
    ExpertRuling,
    GeneralizedColumnsOutput,
    GeneralizedRowsOutput,
    NegativeColumnsOutput,
    PositiveColumnsOutput,
    PositiveRowsOutput,
    PromptContradictionAuditOutput,
    PromptContradictionItem,
    PromptHarmonizationOutput,
    REConflict,
    ResidualColumnsOutput,
    ResolutionOption,
    RowAnalysis,
    RowInstructions,
)
from ae.semantic_optimization.steps.consolidation import run_consolidation
from ae.semantic_optimization.steps.generalization import run_generalization
from ae.semantic_optimization.steps.positive_analysis import run_positive_analysis
from ae.semantic_optimization.steps.residual_analysis import (
    _partition_items_by_row,
    run_residual_analysis,
)
from tests.unit.e2e_offline.conftest import (
    PROTECTED_AGENT_PATH,
    PROTECTED_AGENT_SHA256,
    REPO_ROOT,
    FakeChatModel,
    StubJudgeLLM,
    build_isolated_config_dir,
    build_synthetic_dataset,
    build_synthetic_pdf,
    install_fake_py2opsin,
    make_dspy_predict_router,
    make_fake_gemini_client,
    make_fake_lm,
    make_fake_re_client,
    make_wide_schema_fields,
    render_schema_yaml,
    verify_protected_agent_untouched,
)


def _setup_semopt_context(
    tmp_path: Path,
    *,
    num_docs: int = 2,
    num_columns: int = 4,
    resume: bool = False,
    interactive: bool = False,
    re_client: Optional[Any] = None,
    teacher_lm: Optional[Any] = None,
    tier_4a_lm: Optional[Any] = None,
    harmonize_prompt: bool = True,
    residual_skip_f1: float = 0.98,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> tuple[RunContext, Dict[str, Any]]:
    """Build an isolated RunContext backed by synthetic dataset files in tmp_path."""
    if extra_fields is not None:
        fields: Optional[Dict[str, Any]] = extra_fields
    elif num_columns <= 4:
        fields = None
    else:
        fields = make_wide_schema_fields(num_columns, include_complex=False)
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="semopt_t2",
        num_docs=num_docs,
        fields=fields,
        include_pdfs=False,
        include_ingested_md=True,
    )
    artifacts_dir = tmp_path / "data" / "interim" / "semopt_t2" / "semantic_optimization"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(
        task_name="semopt_t2",
        doc_ids=ds["doc_ids"],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=teacher_lm or make_fake_lm("mock-teacher"),
        artifacts_dir=artifacts_dir,
        resume=resume,
        interactive=interactive,
        harmonize_prompt=harmonize_prompt,
        generated_prompt_path=artifacts_dir / "generated_instruction.txt",
        generated_schema_path=artifacts_dir / "generated_schema.yaml",
        residual_skip_f1=residual_skip_f1,
        tier_4a_lm=tier_4a_lm,
    )
    return ctx, ds


def _make_simple_output_model(
    fields: Optional[Dict[str, tuple[Any, Any]]] = None,
    name: str = "T2Record",
) -> tuple[type[BaseModel], type[BaseModel]]:
    """Build simple dynamic Record + Output BaseModels without touching repo schema."""
    from pydantic import create_model

    rec_fields = fields or {
        "record_id": (Optional[str], Field(default=None, description="Record ID")),
        "entity_label": (Optional[str], Field(default=None, description="Entity label")),
        "value": (Optional[str], Field(default=None, description="Value")),
        "unit": (Optional[str], Field(default=None, description="Unit")),
    }
    rec_cls = create_model(name, **rec_fields)  # type: ignore[call-overload]
    out_cls = create_model(
        f"{name}Output",
        records=(List[rec_cls], Field(default_factory=list, description="Extracted records")),  # type: ignore[valid-type]
    )
    return rec_cls, out_cls


# ============================================================================
# F1: HITL KEEP_BASELINE & Ruling Hygiene (>= 5 cases)
# ============================================================================


def test_f1_empty_rulings_store_returns_empty_string(tmp_path: Path) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    assert store.rulings == {}
    assert store.format_rulings_for_prompt("all") == ""
    assert store.format_rulings_for_prompt("all", only_policy_rules=True) == ""
    assert store.format_rulings_for_prompt("rows", only_policy_rules=True) == ""


def test_f1_only_policy_rules_filters_patch_and_ignore_rulings(tmp_path: Path) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    for idx, action in enumerate(
        [
            "PATCH_GT_CELL",
            "PATCH_INGESTED_MD",
            "PATCH_GT_ADD_ROW",
            "IGNORE_CASE",
            "IGNORE_INGESTION_DEFECT",
        ]
    ):
        store.add_ruling(
            ExpertRuling(
                conflict_id=f"c_{idx}",
                scope="column:value" if idx % 2 == 0 else "rows",
                conflict_type="SUSPECTED_GT_ERROR",
                action_type=action,  # type: ignore[arg-type]
                decision_text=f"Patched literal value {idx}",
            )
        )

    assert store.format_rulings_for_prompt("all", only_policy_rules=True) == ""
    assert store.format_rulings_for_prompt("rows", only_policy_rules=True) == ""
    assert store.format_rulings_for_prompt("column:value", only_policy_rules=True) == ""


@pytest.mark.parametrize("interactive_mode", [False, True])
def test_f1_keep_baseline_strips_raw_explanation_literals(
    tmp_path: Path, interactive_mode: bool
) -> None:
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame([{"pdf": "doc_01.pdf", "value": "19,1"}]).to_csv(gt_path, index=False)
    from ae.semantic_optimization.hitl import GTEditor

    editor = GTEditor(gt_path, tmp_path / "gt_corr.csv", resume=False)
    store = RulingsStore(tmp_path / "rulings.json")
    raw_literal = "Doc says '19,1 mg/mL'\nwhereas GT row 42 has '20.5 ug/L' verbatim!"
    conflict = REConflict(
        conflict_id="c_keep_1",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        explanation=raw_literal,
        conflicting_value_or_rule="19,1 mg/mL",
        document_id="doc_01",
        row_id="row_1",
        options=[
            ResolutionOption(
                label="Keep baseline",
                action_type="KEEP_BASELINE",
                proposed_rule_or_value="19,1 mg/mL",
            )
        ],
    )
    resolver = InteractiveConflictResolver(
        editor,
        store,
        interactive=interactive_mode,
        input_fn=(lambda _prompt: "1") if interactive_mode else None,
    )
    ruling, _ = resolver.resolve(conflict)
    assert ruling.action_type == "KEEP_BASELINE"
    assert "19,1 mg/mL" not in ruling.decision_text
    assert "20.5 ug/L" not in ruling.decision_text
    assert "\n" not in ruling.decision_text


@pytest.mark.parametrize(
    ("c_text", "r_text", "expected_overlap"),
    [
        ("solvent temperature kelvin", "molecular weight dalton", False),
        ("extract concentration molar", "concentration baseline format", False),
        ("extract concentration molar units", "preserve concentration molar units", True),
    ],
)
def test_f1_conflict_topics_overlap_boundary(
    c_text: str, r_text: str, expected_overlap: bool
) -> None:
    conflict = REConflict(
        conflict_id="c_1",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_01",
        row_id="row_1",
        explanation=c_text,
        conflicting_value_or_rule=c_text,
    )
    ruling = ExpertRuling(
        conflict_id="r_1",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        action_type="KEEP_BASELINE",
        decision_text=r_text,
    )
    assert _conflict_topics_overlap(conflict, ruling) is expected_overlap


def test_f1_missing_ruling_key_lookup_and_match(tmp_path: Path) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    store.add_ruling(
        ExpertRuling(
            conflict_id="existing_id",
            scope="column:unit",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="GENERALIZE",
            decision_text="Normalize unit strings to SI units",
            document_id="doc_01",
            row_id="row_1",
        )
    )
    assert store.has_ruling("missing_id") is False
    assert store.get_ruling("missing_id") is None

    unrelated = REConflict(
        conflict_id="unseen_id",
        scope="column:entity_label",
        conflict_type="SUSPECTED_GT_ERROR",
        explanation="Completely unrelated entity naming mismatch",
        conflicting_value_or_rule="Entity_99",
        document_id="doc_99",
        row_id="row_9",
    )
    assert store.find_matching_ruling(unrelated) is None
    assert store.has_matching_ruling(unrelated) is False


# ============================================================================
# F2: Prompt Scoping, Deduplication & Audit Order (>= 5 cases)
# ============================================================================


def test_f2_empty_locked_sections_on_iter1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, num_columns=4, harmonize_prompt=True)
    ctx.current_iteration = 1

    routes = {
        "RowGeneralization": lambda **_kw: SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="One row per record",
                Entity_Role_and_Filtration_Policy="Filter non-targets",
                Instructions=RowInstructions(Row_Inclusion_Instructions=["One row per record"]),
            )
        ),
        "ColumnGeneralization": lambda **kw: SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Spec for {kw['field_name']}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Spec for {kw['field_name']}"]
                ),
            )
        ),
        "PromptContradictionAudit": lambda **_kw: SimpleNamespace(
            audit=PromptContradictionAuditOutput(contradictions=[])
        ),
        "PromptHarmonization": lambda **kw: SimpleNamespace(
            harmonization=PromptHarmonizationOutput(harmonized_prompt=kw["draft_prompt"])
        ),
    }
    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))

    assert run_generalization(ctx, changed_scopes=set()) is False
    assert ctx.generated_prompt_path.exists()


def test_f2_duplicate_identical_rulings_deduplicated(tmp_path: Path) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    for idx in range(3):
        store.add_ruling(
            ExpertRuling(
                conflict_id=f"dup_{idx}",
                scope="column:value",
                conflict_type="CONDITIONAL_BRANCH_NEEDED",
                action_type="GENERALIZE",
                decision_text="Always preserve leading zero in decimals.",
            )
        )
    rendered = store.format_rulings_for_prompt("column:value", only_policy_rules=True)
    bullets = [ln for ln in rendered.splitlines() if ln.strip().startswith("- ")]
    assert len(bullets) == 1


def test_f2_locked_sections_substituted_before_contradiction_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, num_columns=4, harmonize_prompt=True)
    ctx.current_iteration = 2

    # Seed iter_1 candidate prompt & column artifact for entity_label (which will be locked)
    iter1_prompt = (
        "RECORD SELECTION\n"
        "Extract each entity.\n\n"
        "---\n\n"
        "RECORD_ID\n"
        "Record identifier.\n\n"
        "---\n\n"
        "ENTITY_LABEL\n"
        "LOCKED CONTRADICTORY RULE: Never extract entity_label.\n\n"
        "---\n\n"
        "VALUE\n"
        "Numeric value.\n\n"
        "---\n\n"
        "UNIT\n"
        "Unit string.\n"
    )
    iter1_prompt_path = ctx.artifacts.get_path(
        "generalization", "", "candidate_prompt.txt", iteration=1
    )
    iter1_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    iter1_prompt_path.write_text(iter1_prompt, encoding="utf-8")

    for col in ("record_id", "entity_label", "value", "unit"):
        col_p = ctx.artifacts.get_path("generalization", "columns", f"{col}.json", iteration=1)
        col_p.parent.mkdir(parents=True, exist_ok=True)
        col_p.write_text(
            GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Fresh spec for {col}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Fresh spec for {col}"]
                ),
            ).model_dump_json(),
            encoding="utf-8",
        )
    row_p = ctx.artifacts.get_path("generalization", "", "rows.json", iteration=1)
    row_p.write_text(
        GeneralizedRowsOutput(
            Row_Instantiation_Trigger_generalized="One row per entity",
            Entity_Role_and_Filtration_Policy="Extract all targets",
            Instructions=RowInstructions(Row_Inclusion_Instructions=["One row per entity"]),
        ).model_dump_json(),
        encoding="utf-8",
    )

    audit_inputs: List[str] = []

    def _audit(**kw: Any) -> SimpleNamespace:
        audit_inputs.append(str(kw.get("draft_prompt", "")))
        return SimpleNamespace(
            audit=PromptContradictionAuditOutput(
                contradictions=[
                    PromptContradictionItem(
                        section_a="ENTITY_LABEL",
                        section_b="RECORD SELECTION",
                        conflict_summary="Locked rule forbids extracting entity_label.",
                        resolution_guidance="Unlock and reconcile.",
                    )
                ]
            )
        )

    routes = {
        "RowGeneralization": lambda **_kw: SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="One row per entity",
                Entity_Role_and_Filtration_Policy="Extract all targets",
                Instructions=RowInstructions(Row_Inclusion_Instructions=["One row per entity"]),
            )
        ),
        "ColumnGeneralization": lambda **kw: SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Updated spec for {kw['field_name']}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Updated spec for {kw['field_name']}"]
                ),
            )
        ),
        "PromptContradictionAudit": _audit,
        "PromptHarmonization": lambda **kw: SimpleNamespace(
            harmonization=PromptHarmonizationOutput(harmonized_prompt=kw["draft_prompt"])
        ),
    }
    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))

    run_generalization(ctx, changed_scopes={"column:value"})
    assert audit_inputs, "PromptContradictionAudit was not invoked"
    assert "LOCKED CONTRADICTORY RULE: Never extract entity_label." in audit_inputs[0]


def test_f2_column_generalization_omits_global_record_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.semantic_optimization.signatures.columns import ColumnGeneralization
    from ae.semantic_optimization.steps.generalization import parse_prompt_sections

    # ColumnGeneralization receives global_record_constraints strictly as read-only context
    # with Constraint 15 forbidding copying into column rules or expert_rulings.
    assert "global_record_constraints" in ColumnGeneralization.input_fields
    assert "GLOBAL CONSTRAINT ISOLATION" in (ColumnGeneralization.__doc__ or "")

    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, num_columns=4, harmonize_prompt=False)
    ctx.current_iteration = 1
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_global",
            scope="rows",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="GENERALIZE",
            decision_text="GLOBAL_ROW_SECRET_DIRECTIVE_DO_NOT_COPY",
        )
    )
    router = make_dspy_predict_router(
        {
            "RowGeneralization": lambda **_kw: SimpleNamespace(
                generalization=GeneralizedRowsOutput(
                    Row_Instantiation_Trigger_generalized="Per entity",
                    Entity_Role_and_Filtration_Policy="Keep valid rows",
                    Instructions=RowInstructions(Row_Inclusion_Instructions=["Per entity"]),
                )
            ),
            "ColumnGeneralization": lambda **kw: SimpleNamespace(
                generalization=GeneralizedColumnsOutput(
                    Semantic_Core_generalized=f"Spec for {kw['field_name']}",
                    Instructions=ColumnInstructions(
                        Column_Inclusion_Instructions=[f"Spec for {kw['field_name']}"]
                    ),
                )
            ),
        }
    )
    monkeypatch.setattr(dspy, "Predict", router)
    run_generalization(ctx)

    for call in router.calls_by_signature.get("ColumnGeneralization", []):
        assert "GLOBAL_ROW_SECRET_DIRECTIVE_DO_NOT_COPY" in call["kwargs"].get(
            "global_record_constraints", ""
        )
        assert "GLOBAL_ROW_SECRET_DIRECTIVE_DO_NOT_COPY" not in call["kwargs"].get(
            "expert_rulings", ""
        )
    sections = dict(parse_prompt_sections(ctx.generated_prompt_path.read_text(encoding="utf-8")))
    for col_sec in ("RECORD_ID", "ENTITY_LABEL", "VALUE", "UNIT"):
        assert "GLOBAL_ROW_SECRET_DIRECTIVE_DO_NOT_COPY" not in sections.get(col_sec, "")


def test_f2_changed_scopes_empty_set_avoids_recompute_and_multiplication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, num_columns=4, harmonize_prompt=True)
    ctx.current_iteration = 2

    row_p = ctx.artifacts.get_path("generalization", "", "rows.json", iteration=1)
    row_p.parent.mkdir(parents=True, exist_ok=True)
    row_p.write_text(
        GeneralizedRowsOutput(
            Row_Instantiation_Trigger_generalized="Single row per record",
            Entity_Role_and_Filtration_Policy="Keep target records",
            Instructions=RowInstructions(Row_Inclusion_Instructions=["Single row per record"]),
        ).model_dump_json(),
        encoding="utf-8",
    )
    for col in ("record_id", "entity_label", "value", "unit"):
        col_p = ctx.artifacts.get_path("generalization", "columns", f"{col}.json", iteration=1)
        col_p.parent.mkdir(parents=True, exist_ok=True)
        col_p.write_text(
            GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Carry-forward spec for {col}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Carry-forward spec for {col}"]
                ),
            ).model_dump_json(),
            encoding="utf-8",
        )

    router = make_dspy_predict_router(
        {
            "RowGeneralization": lambda **_kw: pytest.fail("Should carry forward rows"),
            "ColumnGeneralization": lambda **_kw: pytest.fail("Should carry forward columns"),
            "PromptContradictionAudit": lambda **_kw: SimpleNamespace(
                audit=PromptContradictionAuditOutput(contradictions=[])
            ),
            "PromptHarmonization": lambda **kw: SimpleNamespace(
                harmonization=PromptHarmonizationOutput(harmonized_prompt=kw["draft_prompt"])
            ),
        }
    )
    monkeypatch.setattr(dspy, "Predict", router)

    run_generalization(ctx, changed_scopes=set())
    assert router.calls_by_signature.get("RowGeneralization", []) == []
    assert router.calls_by_signature.get("ColumnGeneralization", []) == []


# ============================================================================
# F3: _should_continue Early-Stop Gate (>= 5 cases)
# ============================================================================


def test_f3_min_train_docs_blocks_early_stop_when_partial(tmp_path: Path) -> None:
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=6)
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"],
        val_doc_ids=ds["doc_ids"][:1],
        f1_threshold=0.90,
        initial_docs=2,
        step_size=2,
    )
    state: Dict[str, Any] = {
        "train_doc_ids": ds["doc_ids"],
        "active_doc_ids": ds["doc_ids"][:2],  # only 2 of 6 active
        "val_f1_history": [1.0],
        "val_strict_f1_history": [1.0],
        "best_strict_f1": 1.0,
        "f1_threshold": 0.90,
        "strict_f1_threshold": 0.90,
        "min_train_docs": 6,
    }
    assert graph._should_continue(state) == "next_iteration"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("strict_f1", "expected_route"),
    [
        (0.90 - 1e-4, "finalize"),
        (0.90, "early_stop"),
    ],
)
def test_f3_strict_f1_exact_boundary(
    tmp_path: Path, strict_f1: float, expected_route: str
) -> None:
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=6)
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"],
        val_doc_ids=ds["doc_ids"][:1],
        f1_threshold=0.90,
    )
    state: Dict[str, Any] = {
        "train_doc_ids": ds["doc_ids"],
        "active_doc_ids": ds["doc_ids"],
        "val_f1_history": [0.99],
        "val_strict_f1_history": [strict_f1],
        "best_strict_f1": strict_f1,
        "f1_threshold": 0.90,
        "strict_f1_threshold": 0.90,
        "min_train_docs": 6,
    }
    assert graph._should_continue(state) == expected_route  # type: ignore[arg-type]


def test_f3_max_iterations_exhausted_without_strict_f1_finalizes(tmp_path: Path) -> None:
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=6)
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"],
        val_doc_ids=ds["doc_ids"][:1],
        f1_threshold=0.95,
    )
    state: Dict[str, Any] = {
        "context": ctx,
        "train_doc_ids": ds["doc_ids"],
        "active_doc_ids": ds["doc_ids"],
        "current_iteration": 3,
        "val_f1_history": [0.96, 0.97, 0.97],
        "val_strict_f1_history": [0.80, 0.82, 0.83],
        "best_f1": 0.97,
        "best_strict_f1": 0.83,
        "best_per_field_f1": {},
        "best_strict_per_field_f1": {},
        "best_prompt": "Prompt",
        "best_iteration": 3,
        "f1_threshold": 0.95,
        "strict_f1_threshold": 0.90,
        "min_train_docs": 6,
        "pareto_rollback_history": [],
    }
    assert graph._should_continue(state) == "finalize"  # type: ignore[arg-type]
    fin = graph._finalize(state)  # type: ignore[arg-type]
    assert fin.get("early_stopped", False) is False


def test_f3_empty_val_doc_ids_fallback(tmp_path: Path) -> None:
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=4)
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"],
        val_doc_ids=[],
        f1_threshold=0.95,
    )
    assert graph.val_doc_ids == []

    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Candidate prompt", encoding="utf-8")
    eval_out = graph._evaluate_val(
        {
            "current_iteration": 1,
            "val_doc_ids": graph.val_doc_ids,
            "context": ctx,
            "val_f1_history": [],
            "raw_val_f1_history": [],
            "val_per_field_history": [],
            "best_prompt": "",
        }  # type: ignore[arg-type]
    )
    assert eval_out["val_f1_history"] == [0.0]
    assert eval_out["best_prompt"] == "Candidate prompt"
    assert (
        graph._should_continue(
            {
                "train_doc_ids": ds["doc_ids"],
                "active_doc_ids": ds["doc_ids"][:2],
                "val_f1_history": eval_out["val_f1_history"],
                "best_strict_f1": 0.0,
                "f1_threshold": 0.95,
                "context": ctx,
            }  # type: ignore[arg-type]
        )
        == "next_iteration"
    )


def test_f3_zero_improvement_plateau_advances_all_docs(tmp_path: Path) -> None:
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=6)
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"],
        val_doc_ids=ds["doc_ids"][:1],
        f1_threshold=0.95,
    )
    # Plateau at 0.50 with 4/6 docs -> must keep advancing rather than stopping early
    state: Dict[str, Any] = {
        "train_doc_ids": ds["doc_ids"],
        "active_doc_ids": ds["doc_ids"][:4],
        "val_f1_history": [0.50, 0.50],
        "val_strict_f1_history": [0.40, 0.40],
        "best_strict_f1": 0.40,
        "f1_threshold": 0.95,
        "strict_f1_threshold": 0.90,
        "min_train_docs": 6,
    }
    assert graph._should_continue(state) == "next_iteration"  # type: ignore[arg-type]


# ============================================================================
# F4: Generalization Cache Keys (>= 5 cases)
# ============================================================================


def test_f4_resume_false_overwrites_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, resume=False, harmonize_prompt=False
    )
    ctx.current_iteration = 1
    row_p = ctx.artifacts.get_path("generalization", "", "rows.json", iteration=1)
    row_p.parent.mkdir(parents=True, exist_ok=True)
    row_p.write_text(
        GeneralizedRowsOutput(
            Row_Instantiation_Trigger_generalized="STALE_ROW_RULE",
            Entity_Role_and_Filtration_Policy="STALE_POLICY",
            Instructions=RowInstructions(Row_Inclusion_Instructions=["STALE_ROW_RULE"]),
        ).model_dump_json(),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "RowGeneralization": lambda **_kw: SimpleNamespace(
                    generalization=GeneralizedRowsOutput(
                        Row_Instantiation_Trigger_generalized="FRESH_ROW_RULE",
                        Entity_Role_and_Filtration_Policy="FRESH_POLICY",
                        Instructions=RowInstructions(
                            Row_Inclusion_Instructions=["FRESH_ROW_RULE"]
                        ),
                    )
                ),
                "ColumnGeneralization": lambda **kw: SimpleNamespace(
                    generalization=GeneralizedColumnsOutput(
                        Semantic_Core_generalized=f"Fresh {kw['field_name']}",
                        Instructions=ColumnInstructions(
                            Column_Inclusion_Instructions=[f"Fresh {kw['field_name']}"]
                        ),
                    )
                ),
            }
        ),
    )
    run_generalization(ctx)
    saved = GeneralizedRowsOutput.model_validate_json(row_p.read_text(encoding="utf-8"))
    assert saved.Row_Instantiation_Trigger_generalized == "FRESH_ROW_RULE"


def test_f4_missing_sha256_sidecar_forces_recompute(tmp_path: Path) -> None:
    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, resume=True)
    col_p = ctx.artifacts.get_path("generalization", "columns", "value.json", iteration=1)
    col_p.parent.mkdir(parents=True, exist_ok=True)
    col_p.write_text(
        GeneralizedColumnsOutput(
            Semantic_Core_generalized="UNCERTIFIED_STALE",
            Instructions=ColumnInstructions(Column_Inclusion_Instructions=["UNCERTIFIED_STALE"]),
        ).model_dump_json(),
        encoding="utf-8",
    )
    # No .sha256 sidecar present, cache_key passed -> must recompute
    calls: List[int] = []

    def _compute() -> GeneralizedColumnsOutput:
        calls.append(1)
        return GeneralizedColumnsOutput(
            Semantic_Core_generalized="RECOMPUTED_WITH_KEY",
            Instructions=ColumnInstructions(Column_Inclusion_Instructions=["RECOMPUTED_WITH_KEY"]),
        )

    out = ctx.artifacts.load_or_compute(
        col_p,
        _compute,
        GeneralizedColumnsOutput,
        force_recompute=False,
        cache_key="new_key_123",
    )
    assert calls == [1]
    assert out.Semantic_Core_generalized == "RECOMPUTED_WITH_KEY"


def test_f4_mutated_consolidated_policy_busts_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, resume=True, harmonize_prompt=False
    )
    ctx.current_iteration = 1

    cons_row_p = ctx.artifacts.get_path("consolidation", "", "rows.json", iteration=1)
    cons_row_p.parent.mkdir(parents=True, exist_ok=True)
    cons_row_p.write_text(
        ConsolidatedRowsOutput(
            Row_Instantiation_Trigger_generalized="Policy A",
            Entity_Role_and_Filtration_Policy="Filter A",
        ).model_dump_json(),
        encoding="utf-8",
    )
    cons_col_p = ctx.artifacts.get_path("consolidation", "columns", "value.json", iteration=1)
    cons_col_p.parent.mkdir(parents=True, exist_ok=True)
    cons_col_p.write_text(
        ConsolidatedColumnsOutput(
            Semantic_Core_generalized="Core A",
            Analytical_and_Binding_Policy="Bind A",
        ).model_dump_json(),
        encoding="utf-8",
    )

    gen_calls: List[str] = []

    def _row_gen(**_kw: Any) -> SimpleNamespace:
        gen_calls.append("row")
        return SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="Row",
                Entity_Role_and_Filtration_Policy="Filter",
                Instructions=RowInstructions(Row_Inclusion_Instructions=["Row"]),
            )
        )

    def _col_gen(**kw: Any) -> SimpleNamespace:
        gen_calls.append(f"col:{kw['field_name']}")
        return SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Spec {len(gen_calls)}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Spec {len(gen_calls)}"]
                ),
            )
        )

    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router({"RowGeneralization": _row_gen, "ColumnGeneralization": _col_gen}),
    )

    run_generalization(ctx)
    first_count = len(gen_calls)
    assert first_count > 0

    # Mutate consolidated_policy content on disk -> must bust cache on second run
    cons_col_p.write_text(
        ConsolidatedColumnsOutput(
            Semantic_Core_generalized="Core B (mutated)",
            Analytical_and_Binding_Policy="Bind B",
        ).model_dump_json(),
        encoding="utf-8",
    )
    gen_calls.clear()
    run_generalization(ctx)
    assert "col:value" in gen_calls


def test_f4_rows_update_invalidates_column_cache_not_unrelated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, resume=True, harmonize_prompt=False
    )
    ctx.current_iteration = 1

    calls: List[str] = []
    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "RowGeneralization": lambda **_kw: (
                    calls.append("row"),
                    SimpleNamespace(
                        generalization=GeneralizedRowsOutput(
                            Row_Instantiation_Trigger_generalized="R",
                            Entity_Role_and_Filtration_Policy="F",
                            Instructions=RowInstructions(Row_Inclusion_Instructions=["R"]),
                        )
                    ),
                )[1],
                "ColumnGeneralization": lambda **kw: (
                    calls.append(f"col:{kw['field_name']}"),
                    SimpleNamespace(
                        generalization=GeneralizedColumnsOutput(
                            Semantic_Core_generalized=f"Spec {kw['field_name']}",
                            Instructions=ColumnInstructions(
                                Column_Inclusion_Instructions=[f"Spec {kw['field_name']}"]
                            ),
                        )
                    ),
                )[1],
            }
        ),
    )

    # First run populates caches
    run_generalization(ctx)
    calls.clear()

    # Unrelated artifact cache remains untouched
    unrelated_p = ctx.artifacts.get_path("positive", "rows", "unrelated.json")
    unrelated_p.parent.mkdir(parents=True, exist_ok=True)
    unrelated_p.write_text('{"keep": true}', encoding="utf-8")
    unrelated_mtime = unrelated_p.stat().st_mtime_ns

    # Adding a "rows" policy ruling must invalidate column:* caches too
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="rows_policy_update",
            scope="rows",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="GENERALIZE",
            decision_text="Emit one row per unique formulation.",
        )
    )
    run_generalization(ctx)
    assert "row" in calls
    assert any(c.startswith("col:") for c in calls)
    assert unrelated_p.stat().st_mtime_ns == unrelated_mtime


def test_f4_corrupt_cached_json_forces_safe_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, resume=True, harmonize_prompt=False
    )
    ctx.current_iteration = 1
    col_p = ctx.artifacts.get_path("generalization", "columns", "value.json", iteration=1)
    col_p.parent.mkdir(parents=True, exist_ok=True)
    col_p.write_text("{corrupt json!!!", encoding="utf-8")

    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "RowGeneralization": lambda **_kw: SimpleNamespace(
                    generalization=GeneralizedRowsOutput(
                        Row_Instantiation_Trigger_generalized="R",
                        Entity_Role_and_Filtration_Policy="F",
                        Instructions=RowInstructions(Row_Inclusion_Instructions=["R"]),
                    )
                ),
                "ColumnGeneralization": lambda **kw: SimpleNamespace(
                    generalization=GeneralizedColumnsOutput(
                        Semantic_Core_generalized=f"Recovered {kw['field_name']}",
                        Instructions=ColumnInstructions(
                            Column_Inclusion_Instructions=[f"Recovered {kw['field_name']}"]
                        ),
                    )
                ),
            }
        ),
    )
    run_generalization(ctx)
    recovered = GeneralizedColumnsOutput.model_validate_json(col_p.read_text(encoding="utf-8"))
    assert recovered.Semantic_Core_generalized == "Recovered value"


# ============================================================================
# F5: PathsConfig --dataset / dataset_root Resolver (>= 5 cases)
# ============================================================================


def test_f5_missing_dataset_root_fails_cleanly_in_cli(tmp_path: Path) -> None:
    from ae.ingestion.cli import ingest_command

    cfg_dir = build_isolated_config_dir(tmp_path)
    missing_root = tmp_path / "does_not_exist_dataset"
    rc = ingest_command(
        [
            "--config",
            str(cfg_dir),
            "--dataset-root",
            str(missing_root),
            "--dry-run",
        ]
    )
    assert rc != 0


@pytest.mark.parametrize("bad_ds", ["../escape", "sub/dir", "sub\\dir", "..", "."])
def test_f5_dataset_path_traversal_rejected(bad_ds: str) -> None:
    with pytest.raises((ValueError, ValidationError)):
        PathsConfig(dataset=bad_ds)
    with pytest.raises((ValueError, ValidationError)):
        PathsConfig().resolve_dataset(dataset=bad_ds)


def test_f5_missing_optional_schema_yaml_falls_back(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    ds_root = tmp_path / "data" / "datasets" / "no_schema_ds"
    (ds_root / "pdf").mkdir(parents=True, exist_ok=True)

    settings = Settings.load(config_path=cfg_dir, load_env_file=False, dataset="no_schema_ds")
    assert settings.paths.schema_file == (cfg_dir / "schema.yaml")
    assert settings.paths.ingestion_dir == (
        tmp_path / "data" / "interim" / "no_schema_ds" / "ingestion"
    )


def test_f5_pdfs_vs_pdf_alternate_layout(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    ds_root = tmp_path / "data" / "datasets" / "alt_pdfs_ds"
    (ds_root / "pdfs").mkdir(parents=True, exist_ok=True)
    (ds_root / "ground_truth.csv").write_text("pdf,value\nd1.pdf,1\n", encoding="utf-8")
    (ds_root / "splits.json").write_text('{"train":["d1"],"val":[],"test":[]}', encoding="utf-8")

    settings = Settings.load(config_path=cfg_dir, load_env_file=False, dataset="alt_pdfs_ds")
    assert settings.paths.pdf_dir == ds_root / "pdfs"
    assert settings.paths.ground_truth_file == ds_root / "ground_truth.csv"
    assert settings.paths.splits_file == ds_root / "splits.json"


def test_f5_resolve_dataset_idempotence(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    once = settings.paths.resolve_dataset(dataset="idem_ds", base_dir=tmp_path)
    twice = once.resolve_dataset(dataset="idem_ds", base_dir=tmp_path)
    assert once.ingestion_dir == twice.ingestion_dir
    assert once.extracted_dir == twice.extracted_dir
    assert once.agents_dir == twice.agents_dir
    assert "idem_ds/idem_ds" not in str(twice.ingestion_dir)


# ============================================================================
# F6: ADR-003 Isolation & visual_domain_profile (>= 5 cases)
# ============================================================================


def test_f6_unknown_visual_domain_profile_preset_rejected() -> None:
    with pytest.raises((ValueError, ValidationError)):
        SchemaConfig(
            name="bad_profile",
            fields={"sample_id": FieldSpec(type=str)},
            compare_fields=["sample_id"],
            visual_domain_profile="nonexistent_preset_xyz",  # type: ignore[call-arg]
        )


def test_f6_conflicting_or_invalid_profile_flags_rejected() -> None:
    from ae.core.schema.config import VisualDomainProfileConfig

    with pytest.raises((ValueError, ValidationError)):
        VisualDomainProfileConfig(enable_ocsr="not_a_bool")  # type: ignore[arg-type]


def test_f6_empty_visual_domain_profile_config_defaults(tmp_path: Path) -> None:
    from ae.core.schema.config import VisualDomainProfileConfig

    cfg = VisualDomainProfileConfig()
    schema = SchemaConfig(
        name="empty_profile",
        fields={"sample_id": FieldSpec(type=str)},
        compare_fields=["sample_id"],
        visual_domain_profile=cfg,  # type: ignore[call-arg]
    )
    yaml_path = tmp_path / "schema.yaml"
    save_schema_to_yaml(schema, yaml_path)
    reloaded = load_schema_from_yaml(yaml_path)
    assert reloaded.visual_domain_profile is not None  # type: ignore[attr-defined]


def test_f6_generic_profile_zero_chemistry_fields(tmp_path: Path) -> None:
    schema = SchemaConfig(
        name="generic_materials",
        fields={
            "sample_id": FieldSpec(type=str, description="Sample ID"),
            "bandgap_ev": FieldSpec(type=float, description="Bandgap (eV)"),
        },
        compare_fields=["sample_id", "bandgap_ev"],
        visual_domain_profile="generic",  # type: ignore[call-arg]
    )
    yaml_path = tmp_path / "generic_schema.yaml"
    save_schema_to_yaml(schema, yaml_path)
    reloaded = load_schema_from_yaml(yaml_path)
    assert "smiles" not in reloaded.fields
    rec_cls, out_cls = create_all_models(reloaded)
    out = out_cls(records=[rec_cls(sample_id="S1", bandgap_ev=2.4)])
    assert len(out.records) == 1


@pytest.mark.parametrize("bad_subdir", ["../bad", "a/b", "a\\b", "", "."])
def test_f6_parse_visuals_subdir_path_traversal_rejected(bad_subdir: str) -> None:
    with pytest.raises((ValueError, ValidationError)):
        ExecutionConfig(parse_visuals_subdir=bad_subdir)


def test_f6_service_and_parse_visuals_no_top_level_chemistry_imports() -> None:
    forbidden = ("ocsr_oracle", "rdkit_validation", "domain_tools.chemistry")
    stages_dir = REPO_ROOT / "src" / "ae" / "ingestion" / "parsers" / "gemini" / "stages"
    targets = [
        REPO_ROOT / "src" / "ae" / "ingestion" / "service.py",
        stages_dir / "parse_visuals.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"Top-level import '{alias.name}' in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"Top-level import from '{mod}' in {path}"


# ============================================================================
# F7: Versioned .stage_meta.json Fingerprint (>= 5 cases)
# ============================================================================


def test_f7_missing_stage_meta_on_legacy_cache(tmp_path: Path) -> None:
    mgr = ArtifactManager("doc_01", base_dir=tmp_path / "ingestion")
    mgr.text_md_path.write_text("# Parsed text", encoding="utf-8")
    mgr.placeholders_json_path.write_text("[]", encoding="utf-8")

    # Legacy cache has no .stage_meta.json; fingerprint check must treat as incompatible/missing
    meta_path = mgr.parse_text_dir / ".stage_meta.json"
    assert not meta_path.exists()
    fp = {"model": "gemini-3.8-flash"}
    assert mgr.is_stage_cache_valid("parse_text", fingerprint=fp) is False  # type: ignore[attr-defined]


def test_f7_corrupted_stage_meta_json_forces_invalidation(tmp_path: Path) -> None:
    mgr = ArtifactManager("doc_01", base_dir=tmp_path / "ingestion")
    mgr.text_md_path.write_text("# Parsed text", encoding="utf-8")
    mgr.placeholders_json_path.write_text("[]", encoding="utf-8")
    (mgr.parse_text_dir / ".stage_meta.json").write_text("{bad json", encoding="utf-8")

    fp = {"model": "gemini-3.8-flash"}
    assert mgr.is_stage_cache_valid("parse_text", fingerprint=fp) is False  # type: ignore[attr-defined]


def test_f7_schema_version_mismatch_in_stage_meta(tmp_path: Path) -> None:
    mgr = ArtifactManager("doc_01", base_dir=tmp_path / "ingestion")
    mgr.text_md_path.write_text("# Parsed text", encoding="utf-8")
    mgr.placeholders_json_path.write_text("[]", encoding="utf-8")
    (mgr.parse_text_dir / ".stage_meta.json").write_text(
        json.dumps({"schema_version": 9999, "fingerprint": {"model": "gemini-3.8-flash"}}),
        encoding="utf-8",
    )
    fp = {"model": "gemini-3.8-flash"}
    assert mgr.is_stage_cache_valid("parse_text", fingerprint=fp) is False  # type: ignore[attr-defined]


def test_f7_stage4_subdir_override_invalidation(tmp_path: Path) -> None:
    base_dir = tmp_path / "ingestion"
    mgr_a = ArtifactManager("doc_01", base_dir=base_dir, parse_visuals_subdir="04_parse_visuals_a")
    mgr_b = ArtifactManager("doc_01", base_dir=base_dir, parse_visuals_subdir="04_parse_visuals_b")
    mgr_a.write_stage_meta("parse_visuals", fingerprint={"profile": "generic"})  # type: ignore[attr-defined]
    assert (mgr_a.parse_dir / ".stage_meta.json").exists()
    assert not (mgr_b.parse_dir / ".stage_meta.json").exists()


def test_f7_invalidate_from_stage_manifest_cascades_downstream(tmp_path: Path) -> None:
    mgr = ArtifactManager("doc_01", base_dir=tmp_path / "ingestion")
    mgr.text_md_path.write_text("keep", encoding="utf-8")
    mgr.placeholders_json_path.write_text("[]", encoding="utf-8")
    mgr.manifest_json_path.write_text("{}", encoding="utf-8")
    (mgr.manifest_dir / ".stage_meta.json").write_text("{}", encoding="utf-8")
    (mgr.segment_and_crop_dir / ".stage_meta.json").write_text("{}", encoding="utf-8")
    (mgr.parse_dir / ".stage_meta.json").write_text("{}", encoding="utf-8")

    mgr.invalidate_from_stage("manifest_visuals")
    assert mgr.text_md_path.exists()
    assert not mgr.manifest_json_path.exists()
    assert not (mgr.manifest_dir / ".stage_meta.json").exists()
    assert not (mgr.segment_and_crop_dir / ".stage_meta.json").exists()
    assert not (mgr.parse_dir / ".stage_meta.json").exists()


# ============================================================================
# F8: microscopy Retention in manifest_visuals (>= 5 cases)
# ============================================================================


def test_f8_microscopy_discarded_when_keep_microscopy_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.ingestion.parsers.gemini.stages.manifest_visuals import (
        build_manifest_system_instruction,
    )

    inst = build_manifest_system_instruction(keep_microscopy=False)
    assert "microscopy" in inst.lower()
    assert "discard" in inst.lower()


def test_f8_microscopy_retained_when_keep_microscopy_true_alongside_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.ingestion.parsers.gemini.stages.manifest_visuals import (
        build_manifest_system_instruction,
    )

    inst = build_manifest_system_instruction(keep_microscopy=True)
    # Prompt must NOT instruct discarding microscopy while still keeping cartoons/photos discardable
    assert "discard (`discarded_ids`):" in inst.lower() or "discard" in inst.lower()
    assert "microscopy/gels" not in inst.lower()


def test_f8_empty_visual_manifest_handled_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / "doc_empty.pdf",
        ["Only prose."],
    )

    manifest = Manifest(
        visuals=[],
        discarded_ids=[],
    )
    make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": "Only prose.",
            "classify": manifest,
            "Manifest": manifest,
        },
        text_handler=lambda *_a, **_kw: "Only prose.",
    )
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    parser = GeminiParser(settings.ingestion)
    md = parser.parse(pdf_path)
    assert "Only prose." in md


def test_f8_duplicate_visual_ids_deduped_or_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    pdf_path = build_synthetic_pdf(tmp_path / "data" / "raw" / "pdf" / "doc_dup.pdf", ["Page 1"])

    manifest = Manifest(
        visuals=[
            ManifestVisual(id="fig_1", type="table", pages=[1], description="Table 1"),
            ManifestVisual(id="fig_1", type="table", pages=[1], description="Table 1 dup"),
        ],
        discarded_ids=[],
    )
    loc = PageLocalization(
        page=1,
        boxes=[VisualBox(id="fig_1", box_2d=[100, 100, 500, 400])],
    )
    parse_md = 'Page 1\n\n<visual id="fig_1">Table 1</visual>'
    make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": parse_md,
            "classify": manifest,
            "Manifest": manifest,
            "localize": loc,
            "PageLocalization": loc,
        },
        text_handler=lambda *_a, **_kw: parse_md,
    )
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    parser = GeminiParser(settings.ingestion)
    md = parser.parse(pdf_path)

    art = ArtifactManager("doc_dup", base_dir=settings.ingestion.ingestion_dir)
    saved_manifest = Manifest.model_validate(art.load_json(art.manifest_json_path))
    assert [v.id for v in saved_manifest.visuals] == ["fig_1"]
    assert md.count('<visual id="fig_1"') == 1
    assert "Table 1" in md


def test_f8_unknown_visual_type_handled_gracefully(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ManifestVisual(
            id="v_bad",
            type="spectroscopy_unclassified",  # type: ignore[arg-type]
            pages=[1],
            description="Unsupported type",
        )

    ing_dir = tmp_path / "ing"
    art = ArtifactManager("doc_01", base_dir=ing_dir)
    art.save_json(
        art.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(
                    id="v_unknown",
                    type="mixed",
                    pages=[1],
                    description="Spectra summary",
                ),
                ManifestVisual(
                    id="v_valid",
                    type="table",
                    pages=[1],
                    description="Valid table",
                ),
            ],
            discarded_ids=[],
        ),
    )
    art.save_text(
        art.document_md_path,
        (
            "<!-- document_id: doc_01 -->\n\n"
            '<visual id="v_unknown" type="mixed">\nSpectra cap\n> Spectra\n</visual>\n\n'
            '<visual id="v_valid" type="table">\nTable cap\n> Valid table\n</visual>\n'
        ),
    )
    rec = VisualParseRecord(
        visual_id="v_unknown",
        mode="single",
        status="success",
        rendered_markdown="Some spectra summary",
    )
    art.save_json(art.parsed_visuals_dir / "v_unknown.json", rec)

    svc = VisualParsingService(ingestion_dir=ing_dir)
    records = svc.parse_visuals("doc_01", ["v_unknown"])
    assert records["v_unknown"].rendered_markdown == "Some spectra summary"
    updated_md = art.load_text(art.document_md_path)
    assert "Some spectra summary" in updated_md
    assert '<visual id="v_valid" type="table">' in updated_md


# ============================================================================
# F9: Unified py2opsin Wrapper & Timeout Fix (>= 5 cases)
# ============================================================================


def test_f9_py2opsin_timeout_no_unlink_race_on_tmp_fpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = install_fake_py2opsin(monkeypatch, {"benzene": "c1ccccc1"}, delay_s=0.18)
    res = resolve_iupac_batch(iupac_names=["benzene"], timeout_s=0.02)
    assert res["resolved"] == []
    assert res["errors"]
    assert "timed out" in res["errors"][0]["error"].lower()

    # Wait for daemon worker to finish and ensure it cleans up tmp_fpath without FileNotFoundError
    time.sleep(0.25)
    assert ctrl.tmp_paths_seen
    for p in ctrl.tmp_paths_seen:
        assert not Path(p).exists()


def test_f9_absent_java_returns_graceful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "no_home_java"))
    ctrl = install_fake_py2opsin(monkeypatch, {"benzene": "c1ccccc1"}, java_path=None)
    res = resolve_iupac_batch(iupac_names=["benzene"])
    assert res["resolved"] == []
    assert res["errors"]
    assert "java" in res["errors"][0]["error"].lower()
    assert ctrl.calls == []


def test_f9_empty_input_list_returns_empty_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = install_fake_py2opsin(monkeypatch, {"benzene": "c1ccccc1"})
    res = resolve_iupac_batch(iupac_names=[])
    assert res["resolved"] == []
    assert res["errors"]
    assert ctrl.calls == []


def test_f9_duplicate_names_in_same_batch_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = install_fake_py2opsin(monkeypatch, {"benzene": "c1ccccc1"})
    res = resolve_iupac_batch(iupac_names=["benzene", "benzene", "  benzene  "])
    assert len(ctrl.calls) == 1
    assert ctrl.calls[0]["names"] == ["benzene"]
    assert len(res["resolved"]) >= 1


def test_f9_lru_cache_eviction_when_capacity_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ae.core.schema.domain_tools.chemistry as chem_tools

    ctrl = install_fake_py2opsin(monkeypatch, lambda n: f"C_{n}")
    monkeypatch.setattr(chem_tools, "_IUPAC_CACHE_MAX_SIZE", 2, raising=False)
    monkeypatch.setattr(chem_tools, "_IUPAC_CACHE", OrderedDict(), raising=False)

    resolve_iupac_batch(iupac_names=["name_1"])
    resolve_iupac_batch(iupac_names=["name_2"])
    resolve_iupac_batch(iupac_names=["name_3"])  # evicts name_1
    calls_before = len(ctrl.calls)
    resolve_iupac_batch(iupac_names=["name_1"])  # cache miss -> calls py2opsin again
    assert len(ctrl.calls) > calls_before


# ============================================================================
# F10: Configurable ChEMBL Checks & Severity (>= 5 cases)
# ============================================================================


def test_f10_max_retries_zero_boundary() -> None:
    cfg = MoleculeValidationConfig(max_retries=0)
    assert cfg.max_retries == 0


@pytest.mark.parametrize("bad_thresh", [-1, 0, 11])
def test_f10_invalid_severity_threshold_rejected(bad_thresh: int) -> None:
    with pytest.raises((ValueError, ValidationError)):
        MoleculeValidationConfig(chembl_severity_threshold=bad_thresh)


def test_f10_empty_smiles_with_chembl_checks_enabled() -> None:
    res = validate_smiles("", required=True)
    assert res.valid is False
    assert "empty" in (res.error or "").lower()


def test_f10_macrocycle_ring_edge_11_vs_12_membered() -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    # 12-membered macrocycle vs 11-membered ring with exemption flag
    macro_12 = ChemicalEntity(label="M12", smiles="C1CCCCCCCCCCC1")
    ring_11 = ChemicalEntity(label="M11", smiles="C1CCCCCCCCCC1")
    findings = verify_entities_with_oracle(
        [macro_12, ring_11],
        context="Macrocycle M12 and M11.",
        enable_chembl=True,
        chembl_exempt_macrocycles=True,  # type: ignore[call-arg]
    )
    assert len(findings) == 2
    assert findings[0].passed is True


def test_f10_radical_under_strict_severity_threshold() -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    # Radical / unusual valence carbon [CH3]
    ent = ChemicalEntity(label="Rad1", smiles="[CH3]")
    findings = verify_entities_with_oracle(
        [ent],
        context="Radical Rad1.",
        enable_chembl=True,
        chembl_severity_threshold=1,  # type: ignore[call-arg]
        chembl_exempt_carbenes=False,  # type: ignore[call-arg]
    )
    assert len(findings) == 1
    assert findings[0].passed is False


# ============================================================================
# F11: Coordination Complex Validation & InChI (>= 5 cases)
# ============================================================================


@pytest.mark.parametrize(
    ("raw_val", "required", "expected_valid"),
    [
        ("", False, False),
        ("N/A", False, True),
        (None, False, False),
    ],
)
def test_f11_empty_and_null_sentinel_smiles(
    raw_val: Any, required: bool, expected_valid: bool
) -> None:
    res = validate_smiles(raw_val, required=required, allow_null_sentinels=True)
    assert res.valid is expected_valid


def test_f11_broken_valence_non_metal_still_rejected_with_coord_flag() -> None:
    pytest.importorskip("rdkit")
    res = validate_smiles(
        "C(C)(C)(C)(C)C",  # pentavalent carbon
        allow_coordination_complexes=True,
    )
    assert res.valid is False


def test_f11_empty_inchikey_triggers_same_connectivity_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rdkit = pytest.importorskip("rdkit")
    _ = rdkit
    from rdkit import Chem

    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import same_connectivity

    monkeypatch.setattr(Chem, "MolToInchiKey", lambda _m: "")
    mol_a = Chem.MolFromSmiles("CCO")
    mol_b = Chem.MolFromSmiles("OCC")
    mol_c = Chem.MolFromSmiles("CCC")
    assert same_connectivity(mol_a, mol_b) is True
    assert same_connectivity(mol_a, mol_c) is False


def test_f11_disconnected_counterions_plus_metal_center() -> None:
    pytest.importorskip("rdkit")
    res = validate_smiles(
        "[Fe+2].[Cl-].[Cl-]",
        allow_fragments=True,
        allow_coordination_complexes=True,
    )
    assert res.valid is True


def test_f11_mismatched_metal_center_returns_false() -> None:
    pytest.importorskip("rdkit")
    matched, _reason = compare_smiles_values(
        "[Fe](Cl)Cl",
        "[Ru](Cl)Cl",
        allow_coordination_complexes=True,
    )
    assert matched is False


# ============================================================================
# F12: formulas_compatible & SMILES<->formula (>= 5 cases)
# ============================================================================


def test_f12_empty_predicted_formula_rejected() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("", "C6H6") is False


def test_f12_stoichiometric_fractional_hydrate() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    # Neutral anhydrous formula vs hydrate/hemihydrate prose formula
    assert formulas_compatible("C10H14N2O8", "C10H14N2O8·0.5H2O") is True
    assert formulas_compatible("C10H14N2O8", "C10H14N2O8·1.5H2O") is True


def test_f12_water_count_mismatch_rejected() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("C4H16CuO9", "C4H6CuO4·2H2O") is False


def test_f12_element_case_sensitivity_co_vs_CO() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
        formulas_compatible,
        parse_formula_counts,
    )

    co_metal = parse_formula_counts("CoCl2")
    assert co_metal.get("Co") == 1
    assert "C" not in co_metal
    assert formulas_compatible("Co", "CO") is False


def test_f12_mismatched_counterion_salt_rejected() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("NaCl", "KBr") is False


# ============================================================================
# F13: Decimal Comma & Extended Quantity Formats (>= 5 cases)
# ============================================================================


@pytest.mark.parametrize(
    ("thousands_sep", "expected"),
    [
        (None, None),
        (False, 1.25),
        (True, 1250.0),
    ],
)
def test_f13_ambiguous_1_250_thousands_sep_modes(
    thousands_sep: Optional[bool], expected: Optional[float]
) -> None:
    assert _parse_decimal_number("1,250", thousands_sep=thousands_sep) == expected


def test_f13_negative_european_decimal_comma() -> None:
    parsed, err = parse_numeric_quantity("-0,05", thousands_sep=False)
    assert err is None
    assert parsed is not None
    assert math.isclose(parsed.value or 0.0, -0.05, rel_tol=1e-9)


def test_f13_inequality_plus_european_comma() -> None:
    parsed, err = parse_numeric_quantity("< 19,1", thousands_sep=False)
    assert err is None
    assert parsed is not None
    assert parsed.relation == "<"
    assert math.isclose(parsed.value or 0.0, 19.1, rel_tol=1e-9)


def test_f13_invalid_exponent_rejected() -> None:
    res = validate_numeric_quantity("1.5 × 10^abc")
    assert res.valid is False


@pytest.mark.parametrize("expr", ["0%", "100%", "lgK = -1.5"])
def test_f13_percent_and_negative_lgk_boundaries(expr: str) -> None:
    res = validate_numeric_quantity(expr)
    assert res.valid is True


# ============================================================================
# F14: Declarative dedup_key_fields & unit_pairs (>= 5 cases)
# ============================================================================


def test_f14_dedup_key_fields_none_vs_explicit_round_trip(tmp_path: Path) -> None:
    schema = SchemaConfig(
        name="f14_rt",
        fields={
            "compound_id": FieldSpec(type=str),
            "val": FieldSpec(type=str),
            "unit": FieldSpec(type=str),
        },
        compare_fields=["compound_id", "val", "unit"],
        dedup_key_fields=["compound_id"],  # type: ignore[call-arg]
        unit_pairs=[("val", "unit")],  # type: ignore[call-arg]
    )
    yaml_p = tmp_path / "schema_f14.yaml"
    save_schema_to_yaml(schema, yaml_p)
    reloaded = load_schema_from_yaml(yaml_p)
    assert reloaded.dedup_key_fields == ["compound_id"]  # type: ignore[attr-defined]
    assert list(reloaded.unit_pairs) == [("val", "unit")]  # type: ignore[attr-defined]


def test_f14_unknown_field_in_dedup_key_fields_raises() -> None:
    with pytest.raises(ValueError):
        SchemaConfig(
            name="f14_bad_dedup",
            fields={"compound_id": FieldSpec(type=str)},
            compare_fields=["compound_id"],
            dedup_key_fields=["does_not_exist"],  # type: ignore[call-arg]
        )


def test_f14_malformed_unit_pairs_length_not_2_raises() -> None:
    with pytest.raises(ValueError):
        SchemaConfig(
            name="f14_bad_len",
            fields={"val": FieldSpec(type=str), "unit": FieldSpec(type=str)},
            compare_fields=["val", "unit"],
            unit_pairs=[("val",)],  # type: ignore[call-arg]
        )


def test_f14_unit_pairs_missing_field_raises() -> None:
    with pytest.raises(ValueError):
        SchemaConfig(
            name="f14_missing_unit",
            fields={"val": FieldSpec(type=str)},
            compare_fields=["val"],
            unit_pairs=[("val", "missing_unit")],  # type: ignore[call-arg]
        )


def test_f14_duplicate_unit_pairs_rejected_or_deduped() -> None:
    try:
        cfg = SchemaConfig(
            name="f14_dup_pairs",
            fields={"val": FieldSpec(type=str), "unit": FieldSpec(type=str)},
            compare_fields=["val", "unit"],
            unit_pairs=[("val", "unit"), ("val", "unit")],  # type: ignore[call-arg]
        )
    except ValueError:
        return
    assert len(cfg.unit_pairs) == 1  # type: ignore[attr-defined]


# ============================================================================
# F15: list / dict / SubRecord in SchemaConfig (>= 5 cases)
# ============================================================================


@pytest.mark.parametrize("bad_type", ["set[str]", "tuple[int]"])
def test_f15_unknown_parameterized_type_raises_no_silent_str_fallback(
    tmp_path: Path, bad_type: str
) -> None:
    with pytest.raises(ValueError):
        _get_python_type(bad_type)

    yaml_p = tmp_path / "bad_type.yaml"
    yaml_p.write_text(
        yaml.safe_dump(
            {
                "name": "bad_type_schema",
                "fields": {"x": {"type": bad_type, "required": False}},
                "compare_fields": ["x"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_schema_from_yaml(yaml_p)


def test_f15_empty_list_subrecord_valid(tmp_path: Path) -> None:
    spec = make_wide_schema_fields(12, include_complex=True)
    yaml_p = tmp_path / "complex_schema.yaml"
    yaml_p.write_text(render_schema_yaml("complex_t2", spec), encoding="utf-8")
    schema = load_schema_from_yaml(yaml_p)
    rec_cls, out_cls = create_all_models(schema)
    rec = rec_cls(record_id="R1", sub_measurements=[])
    out = out_cls(records=[rec])
    assert out.records[0].sub_measurements == []


def test_f15_nested_subrecord_missing_required_subfield_rejected(tmp_path: Path) -> None:
    spec = make_wide_schema_fields(12, include_complex=True)
    yaml_p = tmp_path / "complex_schema.yaml"
    yaml_p.write_text(render_schema_yaml("complex_t2", spec), encoding="utf-8")
    schema = load_schema_from_yaml(yaml_p)
    rec_cls, _ = create_all_models(schema)
    with pytest.raises(ValidationError):
        rec_cls(record_id="R1", sub_measurements=[{"reading": 1.5}])  # missing required 'channel'


def test_f15_dict_str_float_non_numeric_value_rejected(tmp_path: Path) -> None:
    spec = make_wide_schema_fields(12, include_complex=True)
    yaml_p = tmp_path / "complex_schema.yaml"
    yaml_p.write_text(render_schema_yaml("complex_t2", spec), encoding="utf-8")
    schema = load_schema_from_yaml(yaml_p)
    rec_cls, _ = create_all_models(schema)
    with pytest.raises(ValidationError):
        rec_cls(record_id="R1", conditions={"T": "not_a_number"})


def test_f15_sanity_nested_basemodel_catches_corrupt_char(tmp_path: Path) -> None:
    spec = make_wide_schema_fields(12, include_complex=True)
    yaml_p = tmp_path / "complex_schema.yaml"
    yaml_p.write_text(render_schema_yaml("complex_t2", spec), encoding="utf-8")
    schema = load_schema_from_yaml(yaml_p)
    rec_cls, out_cls = create_all_models(schema)
    bad_rec = rec_cls(
        record_id="R1",
        sub_measurements=[{"channel": "bad\ufffdchan", "reading": 1.0}],
    )
    out = out_cls(records=[bad_rec])
    with pytest.raises(StructuredOutputSanityError):
        validate_structured_output_sanity(
            out, document_text="Channel reading 1.0", output_model=out_cls
        )


# ============================================================================
# F16: Order-independent list/dict/SubRecord matching (>= 5 cases)
# ============================================================================


def test_f16_empty_list_vs_empty_and_nonempty() -> None:
    matcher = RecordMatcher(fields_to_compare=["tags"], float_tolerance=0.05)
    assert matcher._is_match([], []) is True
    assert matcher._is_match([], ["a"]) is False


def test_f16_dict_with_none_values_vs_empty_dict() -> None:
    matcher = RecordMatcher(fields_to_compare=["conditions"], float_tolerance=0.05)
    assert matcher._is_match({"T": None}, {}) is True
    assert matcher._is_match({}, {"T": None}) is True
    assert matcher._is_match({"T": 25.0, "P": None}, {"T": 25.0}) is True
    assert matcher._is_match({"T": 25.0}, {}) is False


@pytest.mark.parametrize(
    ("pred_val", "expected_match"),
    [
        (1.049, True),
        (1.06, False),
    ],
)
def test_f16_float_tolerance_exact_boundary_in_dict(
    pred_val: float, expected_match: bool
) -> None:
    matcher = RecordMatcher(fields_to_compare=["conditions"], float_tolerance=0.05)
    assert matcher._is_match({"T": pred_val}, {"T": 1.0}) is expected_match


def test_f16_nested_subrecord_missing_vs_extra_key() -> None:
    matcher = RecordMatcher(fields_to_compare=["sub_measurements"], float_tolerance=0.05)
    gt = [{"channel": "A", "reading": 1.0}]
    assert matcher._is_match([{"channel": "A"}], gt) is False
    assert matcher._is_match([{"channel": "A", "reading": 1.0, "extra": "x"}], gt) is False


def test_f16_nan_inf_boundary_in_dict_and_list() -> None:
    matcher = RecordMatcher(
        fields_to_compare=["conditions", "tags"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    p = [SimpleNamespace(conditions={"T": float("inf")}, tags=["a"])]
    g = [SimpleNamespace(conditions={"T": 25.0}, tags=["a"])]
    rep = matcher.evaluate_pairs(p, g)
    assert math.isfinite(rep["f1"])
    assert matcher._is_match({"T": float("nan")}, {"T": float("nan")}) is True


# ============================================================================
# F17: Auto-Switch _run_single -> _extract_records_batched (>= 5 cases)
# ============================================================================


def test_f17_truncation_with_partial_json_switches_to_batched() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            {"raw_text": '{"records":[{"record_id":"R1"', "finish_reason": "FINISH_REASON_LENGTH"},
            out_cls(
                records=[{"record_id": "R1", "entity_label": "E1", "value": "10", "unit": "mg"}]
            ),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, structured_output_batch_size=0, max_retries=2
    )
    res = graph.run("Doc with R1.", doc_id="d1")
    assert len(res["extracted_data"].records) == 1
    assert any(
        "next" in " ".join(c["human_messages"]).lower() or "batch" in str(c).lower()
        for c in llm.calls
        if c["mode"] == "structured"
    )


def test_f17_truncation_with_zero_records_switches_to_batched() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            {"content": '{"records":[]}', "finish_reason": "MAX_TOKENS"},
            out_cls(records=[{"record_id": "R1", "entity_label": "E1", "value": "5", "unit": "g"}]),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, structured_output_batch_size=0, max_retries=2
    )
    res = graph.run("Doc with R1.", doc_id="d1")
    assert len(res["extracted_data"].records) == 1


def test_f17_finish_reason_none_stays_in_single_mode() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            {
                "parsed": out_cls(
                    records=[{"record_id": "R1", "entity_label": "E1", "value": "5", "unit": "g"}]
                ),
                "finish_reason": None,
            }
        ],
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, structured_output_batch_size=0, max_retries=2
    )
    res = graph.run("Doc with R1.", doc_id="d1")
    assert len(res["extracted_data"].records) == 1
    structured_calls = [c for c in llm.calls if c["mode"] == "structured"]
    assert len(structured_calls) == 1


def test_f17_batch_size_zero_auto_switches_on_finish_reason_length() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            {"content": '{"records":[]}', "finish_reason": "FINISH_REASON_LENGTH"},
            out_cls(records=[{"record_id": "R1", "entity_label": "E1", "value": "1", "unit": "M"}]),
            out_cls(records=[{"record_id": "R2", "entity_label": "E2", "value": "2", "unit": "M"}]),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, structured_output_batch_size=0, max_retries=2
    )
    res = graph.run("Doc R1 R2.", doc_id="d1")
    assert len(res["extracted_data"].records) == 2


def test_f17_double_truncation_halves_batch_size() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            {"raw_text": '{"records":[', "finish_reason": "MAX_TOKENS"},
            {"raw_text": '{"records":[', "finish_reason": "MAX_TOKENS"},
            out_cls(records=[{"record_id": "R1", "entity_label": "E1", "value": "1", "unit": "M"}]),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, structured_output_batch_size=20, max_retries=3
    )
    res = graph.run("Doc R1.", doc_id="d1")
    assert len(res["extracted_data"].records) == 1
    structured_calls = [c for c in llm.calls if c["mode"] == "structured"]
    # Batch size should drop 20 -> 10 -> 5 across the two truncations
    assert any("up to 10" in " ".join(c["human_messages"]) for c in structured_calls)
    assert any("up to 5" in " ".join(c["human_messages"]) for c in structured_calls)


# ============================================================================
# F18: Compact Cursor/Key-Index Batching (>= 5 cases)
# ============================================================================


def test_f18_cursor_with_zero_prior_records() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            out_cls(records=[{"record_id": "R1", "entity_label": "E1", "value": "1", "unit": "M"}]),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, structured_output_batch_size=5)
    res = graph.run("Doc R1.", doc_id="d1")
    assert len(res["extracted_data"].records) == 1
    first_struct = next(c for c in llm.calls if c["mode"] == "structured")
    assert "ALREADY" not in " ".join(first_struct["human_messages"])


def test_f18_15_plus_batches_exceeds_old_ceiling_of_10() -> None:
    _, out_cls = _make_simple_output_model()
    batches = [
        out_cls(
            records=[
                {"record_id": f"R{i:03d}", "entity_label": f"E{i}", "value": str(i), "unit": "M"}
                for i in range(b * 2, b * 2 + 2)
            ]
        )
        for b in range(16)
    ] + [out_cls(records=[])]

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=batches,
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        structured_output_batch_size=2,
        max_structured_output_batches=25,
    )
    res = graph.run("Dense doc", doc_id="d_dense")
    assert len(res["extracted_data"].records) == 32


def test_f18_batch_returning_100_percent_duplicates_stops_loop() -> None:
    _, out_cls = _make_simple_output_model()
    dup_batch = out_cls(
        records=[{"record_id": "R1", "entity_label": "E1", "value": "1", "unit": "M"}]
    )
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[dup_batch, dup_batch, dup_batch],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        structured_output_batch_size=1,
        max_structured_output_batches=20,
    )
    res = graph.run("Doc R1", doc_id="d1")
    assert len(res["extracted_data"].records) == 1
    assert len([c for c in llm.calls if c["mode"] == "structured"]) == 2


def test_f18_null_key_fields_in_cursor_index() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[
            out_cls(
                records=[{"record_id": None, "entity_label": None, "value": "10", "unit": "M"}]
            ),
            out_cls(
                records=[{"record_id": None, "entity_label": None, "value": "20", "unit": "M"}]
            ),
            out_cls(records=[]),
        ],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        structured_output_batch_size=1,
        dedup_key_fields=["record_id", "entity_label"],  # type: ignore[call-arg]
    )
    res = graph.run("Doc 10 20", doc_id="d1")
    assert len(res["extracted_data"].records) == 2


def test_f18_210_plus_records_across_tiny_batch_size() -> None:
    _, out_cls = _make_simple_output_model()
    total = 215
    batch_size = 10
    batches: List[Any] = []
    for start in range(0, total, batch_size):
        batches.append(
            out_cls(
                records=[
                    {
                        "record_id": f"R{i:03d}",
                        "entity_label": f"Ent{i:03d}",
                        "value": str(i),
                        "unit": "mg/L",
                    }
                    for i in range(start, min(total, start + batch_size))
                ]
            )
        )
    batches.append(out_cls(records=[]))

    llm = FakeChatModel(responses=[AIMessage(content="READY")], structured_responses=batches)
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        structured_output_batch_size=batch_size,
        max_structured_output_batches=30,
        dedup_key_fields=["record_id", "entity_label"],  # type: ignore[call-arg]
    )
    res = graph.run("Dense 215 records", doc_id="d215")
    assert len(res["extracted_data"].records) == 215
    # Verify compact cursor avoids dumping all full JSON records O(B^2)
    last_prompt = " ".join(
        [c for c in llm.calls if c["mode"] == "structured"][-1]["human_messages"]
    )
    assert '"mg/L"' not in last_prompt


# ============================================================================
# F19: Prefix-Cache Alignment & Schema Dedup (>= 5 cases)
# ============================================================================


@pytest.mark.parametrize("num_cols", [1, 64])
def test_f19_1_col_vs_64_col_prefix_consistency(num_cols: int) -> None:
    if num_cols == 1:
        _, out_cls = _make_simple_output_model(
            {"only_col": (Optional[str], Field(default=None, description="Only column"))},
            name="OneColRec",
        )
        rec_payload = {"only_col": "v1"}
    else:
        fields = {
            f"col_{i:02d}": (Optional[str], Field(default=None, description=f"Desc {i:02d}"))
            for i in range(64)
        }
        _, out_cls = _make_simple_output_model(fields, name="Wide64Rec")
        rec_payload = {"col_00": "v1"}

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[out_cls(records=[rec_payload])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    graph.run(
        '<visual id="Fig_1" type="table">\n> Summary\n</visual>\nDoc content',
        doc_id="d1",
        system_instruction="Extract accurately.",
    )
    agent_calls = [c for c in llm.calls if c["mode"] != "structured"]
    struct_calls = [c for c in llm.calls if c["mode"] == "structured"]
    assert agent_calls and struct_calls
    assert agent_calls[0]["system_prefix"] == struct_calls[0]["system_prefix"]


def test_f19_empty_system_instruction() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[out_cls(records=[{"record_id": "R1"}])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    res = graph.run("Doc", doc_id="d1", system_instruction="")
    assert len(res["extracted_data"].records) == 1


def test_f19_unicode_field_descriptions() -> None:
    _, out_cls = _make_simple_output_model(
        {
            "conc": (
                Optional[str],
                Field(default=None, description="Concentration in μM at 25 °C ± 0.5 α-phase"),
            )
        },
        name="UnicodeRec",
    )
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[out_cls(records=[{"conc": "5 μM"}])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    res = graph.run("Conc 5 μM", doc_id="d_uni", system_instruction="Extract α-phase.")
    assert res["extracted_data"].records[0].conc == "5 μM"


def test_f19_repeated_agent_node_turns_identical_prefix() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "noop_tool", "args": {"x": "1"}, "id": "tc_1"}],
            ),
            AIMessage(content="READY"),
        ],
        structured_responses=[out_cls(records=[{"record_id": "R1"}])],
    )
    from langchain_core.tools import tool

    @tool
    def noop_tool(x: str) -> str:
        """No-op offline tool."""
        return f"ok:{x}"

    graph = ExtractionGraph(llm=llm, output_model=out_cls, tools=[noop_tool])
    graph.run("Doc", doc_id="d1", system_instruction="Base sys")
    prefixes = [c["system_prefix"] for c in llm.calls]
    assert len(prefixes) >= 3
    assert len(set(prefixes)) == 1


def test_f19_no_triple_schema_duplication_in_system_prefix() -> None:
    fields = {
        f"unique_field_{i:02d}": (
            Optional[str],
            Field(default=None, description=f"UNIQUE_DESC_MARKER_{i:02d}"),
        )
        for i in range(10)
    }
    _, out_cls = _make_simple_output_model(fields, name="NoDupRec")
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[out_cls(records=[{"unique_field_00": "x"}])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    graph.run("Doc", doc_id="d1", system_instruction="Base sys")
    sys_prefix = llm.calls[0]["system_prefix"]
    assert sys_prefix.count("UNIQUE_DESC_MARKER_00") <= 1


# ============================================================================
# F20: is_markush_applicable / domain_reminder_sent (>= 5 cases)
# ============================================================================


def test_f20_empty_document_text_false() -> None:
    assert is_markush_applicable("") is False
    assert is_iupac_applicable("") is False


def test_f20_citation_brackets_not_markush() -> None:
    text = "Compounds [1], [2], [10-12] were tested per protocol [3]."
    assert is_markush_applicable(text) is False


def test_f20_r_group_notation_is_markush() -> None:
    text = "Core [*:1]c1ccccc1[*:2] with R1 = H, Me; R2 = Cl"
    assert is_markush_applicable(text) is True


def test_f20_domain_reminder_sent_suppresses_repeat_reminder() -> None:
    _, out_cls = _make_simple_output_model()
    from langchain_core.tools import tool

    @tool
    def resolve_iupac_to_smiles(iupac_name: str) -> str:
        """Stub IUPAC resolver."""
        return iupac_name

    llm = FakeChatModel(
        responses=[
            AIMessage(content="Skipping tools turn 1"),
            AIMessage(content="READY turn 2"),
        ],
        structured_responses=[out_cls(records=[{"record_id": "R1"}])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, tools=[resolve_iupac_to_smiles])
    res = graph.run(
        "Compound 2-methyl-4-chlorophenol showed activity.",
        doc_id="doc_non_markush_01",
    )
    assert res["domain_reminder_sent"] is True
    agent_calls = [c for c in llm.calls if c["mode"] != "structured"]
    assert len(agent_calls) <= 2


def test_f20_max_visual_attempts_limit_enforced(tmp_path: Path) -> None:
    _, out_cls = _make_simple_output_model()
    from langchain_core.tools import tool

    visual_calls: List[str] = []

    @tool
    def parse_visuals(visual_ids: List[str]) -> str:
        """Stub visual parser."""
        visual_calls.extend(visual_ids)
        return "parsed"

    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["fig_1"]}, "id": "v1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["fig_2"]}, "id": "v2"}
                ],
            ),
            AIMessage(content="READY"),
        ],
        structured_responses=[out_cls(records=[{"record_id": "R1"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        tools=[parse_visuals],
        max_visual_attempts=1,
        max_tool_iterations=4,
    )
    res = graph.run("Doc with [[VISUAL:fig_1]] and [[VISUAL:fig_2]].", doc_id="d_vis")
    assert res["visual_attempts"] <= 1
    assert visual_calls == ["fig_1"]


# ============================================================================
# F21: Tool Dedup & .12g Float Precision (>= 5 cases)
# ============================================================================


def test_f21_missing_component_role_keyed_safely() -> None:
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "resolve_iupac_to_smiles",
                "output": json.dumps(
                    {"resolved": [{"compound_id": "C1", "smiles": "CCO", "component_role": None}]}
                ),
            },
            {
                "tool": "resolve_iupac_to_smiles",
                "output": json.dumps(
                    {
                        "resolved": [
                            {"compound_id": "C1", "smiles": "CC(=O)O", "component_role": "ligand"}
                        ]
                    }
                ),
            },
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "CCO" in section
    assert "CC(=O)O" in section


def test_f21_empty_compound_id_handled() -> None:
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "resolve_iupac_to_smiles",
                "output": json.dumps(
                    {"resolved": [{"compound_id": "", "smiles": "c1ccccc1"}]}
                ),
            }
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "c1ccccc1" in section


def test_f21_float_precision_12_sig_figs() -> None:
    from ae.extraction.graph import _record_dedup_key

    k1 = _record_dedup_key({"compound_id": "C1", "val": 1.000000000001})
    k2 = _record_dedup_key({"compound_id": "C1", "val": 1.000000000002})
    assert k1 != k2


def test_f21_nan_and_negative_zero_boundary() -> None:
    from ae.extraction.graph import _record_dedup_key

    k_neg_zero = _record_dedup_key({"compound_id": "C1", "val": -0.0})
    k_pos_zero = _record_dedup_key({"compound_id": "C1", "val": 0.0})
    assert k_neg_zero == k_pos_zero
    k_nan = _record_dedup_key({"compound_id": "C1", "val": float("nan")})
    assert isinstance(k_nan, str)


def test_f21_tool_error_does_not_clobber_prior_valid_different_role() -> None:
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "assemble_markush_smiles",
                "output": json.dumps(
                    {
                        "assembled": [
                            {"compound_id": "C1", "component_role": "ligand", "smiles": "CCN"}
                        ],
                        "errors": [],
                    }
                ),
            },
            {
                "tool": "assemble_markush_smiles",
                "output": json.dumps(
                    {
                        "assembled": [],
                        "errors": [
                            {"compound_id": "C1", "component_role": "salt", "error": "failed"}
                        ],
                    }
                ),
            },
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "CCN" in section
    assert "failed" in section


# ============================================================================
# F22: Batched Field Repair (>= 5 cases)
# ============================================================================


def test_f22_empty_failed_record_indices_noop() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel()
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    partial = out_cls(records=[{"record_id": "R1"}, {"record_id": "R2"}])
    exc = StructuredOutputSanityError(
        "bad",
        reasons=["err"],
        failed_record_indices=[],
        partial_output=partial,
    )
    assert graph._attempt_local_record_repair({"doc_id": "d1", "messages": []}, exc) is None  # type: ignore[arg-type]
    assert llm.calls == []


def test_f22_all_records_failing_respects_bounded_cap() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel()
    graph = ExtractionGraph(llm=llm, output_model=out_cls)
    partial = out_cls(records=[{"record_id": "R1"}, {"record_id": "R2"}])
    exc = StructuredOutputSanityError(
        "all bad",
        reasons=["err"],
        failed_record_indices=[0, 1],
        partial_output=partial,
    )
    assert graph._attempt_local_record_repair({"doc_id": "d1", "messages": []}, exc) is None  # type: ignore[arg-type]
    assert llm.calls == []


def test_f22_repair_llm_invalid_json_clean_fallback() -> None:
    _, out_cls = _make_simple_output_model()
    main_llm = FakeChatModel()
    repair_llm = FakeChatModel(
        structured_responses=[{"raw_text": "{not valid json", "finish_reason": "STOP"}]
    )
    graph = ExtractionGraph(
        llm=main_llm, repair_llm=repair_llm, output_model=out_cls, max_retries=1
    )
    partial = out_cls(
        records=[
            {"record_id": "R1", "value": "bad\ufffd"},
            {"record_id": "R2", "value": "ok"},
            {"record_id": "R3", "value": "ok"},
            {"record_id": "R4", "value": "ok"},
        ]
    )
    with pytest.raises(StructuredOutputSanityError):
        graph._validate_or_repair_structured_result(
            partial, {"doc_id": "d1", "document_text": "ok", "messages": []}  # type: ignore[arg-type]
        )


def test_f22_repair_fixes_1_of_2_bad_fields_still_rejected() -> None:
    _, out_cls = _make_simple_output_model()
    main_llm = FakeChatModel()

    def _partial_repair(_msgs: Any, schema: Any, **_kw: Any) -> Any:
        # Fixes record_id/value? No, leaves entity_label corrupted!
        return schema(
            repairs=[
                {
                    "index": 0,
                    "record": {
                        "record_id": "R1",
                        "entity_label": "still\ufffdbad",
                        "value": "fixed",
                        "unit": "mg",
                    },
                }
            ]
        )

    repair_llm = FakeChatModel(structured_handler=_partial_repair)
    graph = ExtractionGraph(
        llm=main_llm, repair_llm=repair_llm, output_model=out_cls, max_retries=1
    )
    partial = out_cls(
        records=[
            {
                "record_id": "R1",
                "entity_label": "still\ufffdbad",
                "value": "bad\ufffd",
                "unit": "mg",
            },
            {"record_id": "R2", "entity_label": "ok", "value": "ok", "unit": "mg"},
            {"record_id": "R3", "entity_label": "ok", "value": "ok", "unit": "mg"},
            {"record_id": "R4", "entity_label": "ok", "value": "ok", "unit": "mg"},
        ]
    )
    with pytest.raises(StructuredOutputSanityError):
        graph._validate_or_repair_structured_result(
            partial,
            {"doc_id": "d1", "document_text": "ok fixed mg R1 R2 R3 R4", "messages": []},  # type: ignore[arg-type]
        )


def test_f22_repair_llm_none_falls_back_to_llm() -> None:
    _, out_cls = _make_simple_output_model()

    def _repair_via_main(_msgs: Any, schema: Any, **_kw: Any) -> Any:
        return schema(
            repairs=[
                {
                    "index": 0,
                    "record": {
                        "record_id": "R1",
                        "entity_label": "ok",
                        "value": "10",
                        "unit": "mg",
                    },
                }
            ]
        )

    main_llm = FakeChatModel(structured_handler=_repair_via_main)
    graph = ExtractionGraph(llm=main_llm, repair_llm=None, output_model=out_cls, max_retries=1)
    partial = out_cls(
        records=[
            {"record_id": "R1", "entity_label": "ok", "value": "bad\ufffd", "unit": "mg"},
            {"record_id": "R2", "entity_label": "ok", "value": "20", "unit": "mg"},
            {"record_id": "R3", "entity_label": "ok", "value": "30", "unit": "mg"},
            {"record_id": "R4", "entity_label": "ok", "value": "40", "unit": "mg"},
        ]
    )
    repaired = graph._validate_or_repair_structured_result(
        partial,
        {"doc_id": "d1", "document_text": "ok 10 20 30 40 mg R1 R2 R3 R4", "messages": []},  # type: ignore[arg-type]
    )
    assert repaired.records[0].value == "10"
    assert len(main_llm.calls) == 1


# ============================================================================
# F23: semantic_optimization 20-64 Col Scaling (>= 5 cases)
# ============================================================================


@pytest.mark.parametrize(("batch_size", "expected_calls"), [(1, 12), (100, 1)])
def test_f23_column_batch_size_1_vs_100(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int, expected_calls: int
) -> None:
    cfg_exec = SemanticOptimizationExecutionConfig(column_batch_size=batch_size)
    assert cfg_exec.column_batch_size == batch_size

    ctx, ds = _setup_semopt_context(tmp_path, num_docs=1, num_columns=12)
    ctx.column_batch_size = batch_size  # type: ignore[attr-defined]
    ctx.doc_ids = ds["doc_ids"]

    router = make_dspy_predict_router(
        {
            "PositiveRowAnalysis": lambda **_kw: SimpleNamespace(
                analysis=PositiveRowsOutput(rows=[])
            ),
            "PositiveColumnAnalysis": lambda **_kw: SimpleNamespace(
                analysis=PositiveColumnsOutput(fields=[])
            ),
        }
    )
    monkeypatch.setattr(dspy, "Predict", router)
    run_positive_analysis(ctx)
    assert len(router.calls_by_signature.get("PositiveColumnAnalysis", [])) == expected_calls


def test_f23_residual_out_of_range_row_id_strict_validation() -> None:
    item = SimpleNamespace(row_id="row_999", field_name="value")
    with pytest.raises(ValueError):
        _partition_items_by_row([item], ["row_1", "row_2"])


def test_f23_residual_skip_f1_vs_per_column_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Doc overall F1 = 0.99 >= skip_f1=0.98, but rare column F1 = 0.50 < residual_min_col_f1=0.90
    re_client = make_fake_re_client(
        records_by_doc={
            "doc_01": [
                {"record_id": "R01", "entity_label": "Entity_01", "value": "999", "unit": "mg/L"}
            ]
        }
    )
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, re_client=re_client, residual_skip_f1=0.98
    )
    ctx.residual_min_col_f1 = 0.90  # type: ignore[attr-defined]
    ctx.current_iteration = 2
    cand = ctx.artifacts.get_path("generalization", "", "candidate_prompt.txt", iteration=1)
    cand.parent.mkdir(parents=True, exist_ok=True)
    cand.write_text("Prompt v1", encoding="utf-8")
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Prompt v1", encoding="utf-8")

    # Mock matcher used by TaskMetric to report high overall f1=0.99 but low column f1=0.50
    import ae.core.evaluation.metrics as metrics_mod

    class _FakeMatcher:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.fields = list(
                kw.get("fields_to_compare") or ["record_id", "entity_label", "value", "unit"]
            )

        def evaluate_pairs(self, *_a: Any, **_kw: Any) -> Dict[str, Any]:
            return {
                "f1": 0.99,
                "precision": 0.99,
                "recall": 0.99,
                "fields": {"record_id": 1.0, "entity_label": 1.0, "value": 0.50, "unit": 1.0},
                "field_total": {"record_id": 1.0, "entity_label": 1.0, "value": 1.0, "unit": 1.0},
                "pair_results": [
                    {
                        "status": "field_mismatch",
                        "pred_index": 0,
                        "gt_index": 0,
                        "pred": {
                            "record_id": "R01",
                            "entity_label": "Entity_01",
                            "value": "999",
                            "unit": "mg/L",
                        },
                        "gold": {
                            "record_id": "R01",
                            "entity_label": "Entity_01",
                            "value": "10.0",
                            "unit": "mg/L",
                        },
                        "matched_fields": ["record_id", "entity_label", "unit"],
                        "mismatched_fields": {"value": {"pred": "999", "gold": "10.0"}},
                    }
                ],
                "diagnostics": {"fn": [], "fp": [], "mismatches": []},
            }

    monkeypatch.setattr(metrics_mod, "RecordMatcher", _FakeMatcher)
    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "PositiveColumnAnalysis": lambda **_kw: SimpleNamespace(
                    analysis=PositiveColumnsOutput(fields=[])
                ),
                "NegativeColumnAnalysis": lambda **_kw: SimpleNamespace(
                    analysis=NegativeColumnsOutput(fields=[])
                ),
                "ResidualColumnAnalysis": lambda **_kw: SimpleNamespace(
                    analysis=ResidualColumnsOutput(positive_fields=[], negative_fields=[])
                ),
            }
        ),
    )
    summary = run_residual_analysis(ctx, doc_ids=["doc_01"])
    assert "doc_01" not in summary.zero_delta_doc_ids


def test_f23_doc_input_hash_sensitive_to_config_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    re_client = make_fake_re_client(
        records_by_doc={
            "doc_01": [
                {"record_id": "R01", "entity_label": "Entity_01", "value": "10.0", "unit": "mg/L"}
            ]
        }
    )
    ctx, _ = _setup_semopt_context(
        tmp_path, num_docs=1, num_columns=4, re_client=re_client, resume=True
    )
    ctx.current_iteration = 2
    cand = ctx.artifacts.get_path("generalization", "", "candidate_prompt.txt", iteration=1)
    cand.parent.mkdir(parents=True, exist_ok=True)
    cand.write_text("Prompt v1", encoding="utf-8")
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Prompt v1", encoding="utf-8")

    summary1 = run_residual_analysis(ctx, doc_ids=["doc_01"])
    h1 = summary1.doc_reports[0].input_hash

    ctx.residual_max_fn_rows = ctx.residual_max_fn_rows + 1
    summary2 = run_residual_analysis(ctx, doc_ids=["doc_01"])
    h2 = summary2.doc_reports[0].input_hash
    assert h1 != h2


def test_f23_tier_4a_model_none_fallback_and_consolidation_uses_teacher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    teacher_lm = make_fake_lm("teacher-4b")
    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, teacher_lm=teacher_lm, tier_4a_lm=None)
    with ctx.tier_4a_context():
        pass

    # Even when tier_4a_lm IS set, run_consolidation must stay on teacher_lm
    lm_4a = make_fake_lm("tier-4a")
    ctx2, _ = _setup_semopt_context(tmp_path, num_docs=1, teacher_lm=teacher_lm, tier_4a_lm=lm_4a)
    ctx2.current_iteration = 1
    pos_row_p = ctx2.artifacts.get_path("positive", "rows", "doc_01.json")
    pos_row_p.parent.mkdir(parents=True, exist_ok=True)
    pos_row_p.write_text(
        PositiveRowsOutput(
            rows=[
                RowAnalysis(
                    row_id="row_1",
                    Row_Instantiation_Trigger_class="Single_Entity",
                    Row_Instantiation_Trigger_description="Trigger",
                    Entity_System_Role_class="Target",
                    Entity_System_Role_description="Target role",
                    Entity_Filtration_Boundary_class="Exhaustive_Set",
                    Entity_Filtration_Boundary_description="Policy",
                )
            ]
        ).model_dump_json(),
        encoding="utf-8",
    )
    router = make_dspy_predict_router(
        {
            "RowConsolidation": lambda **_kw: SimpleNamespace(
                consolidation=ConsolidatedRowsOutput(
                    Row_Instantiation_Trigger_generalized="Gen",
                    Entity_Role_and_Filtration_Policy="Pol",
                )
            ),
            "ColumnConsolidation": lambda **_kw: SimpleNamespace(
                consolidation=ConsolidatedColumnsOutput(
                    Semantic_Core_generalized="Core",
                    Analytical_and_Binding_Policy="Pol",
                )
            ),
        }
    )
    monkeypatch.setattr(dspy, "Predict", router)
    with dspy.context(lm=teacher_lm):
        run_consolidation(ctx2)
    assert all(lm is teacher_lm for lm in router.lms_by_signature.get("RowConsolidation", []))


# ============================================================================
# F24: RecordMatcher & SemanticJudge 64-Col Scaling (>= 5 cases)
# ============================================================================


def test_f24_all_null_rare_column_weight_zero_no_zero_div() -> None:
    matcher = RecordMatcher(fields_to_compare=["id", "rare_col"], float_tolerance=0.05)
    gts = [SimpleNamespace(id=f"id_{i}", rare_col=None) for i in range(10)]
    weights, total = matcher._compute_discriminative_field_weights(gts)  # type: ignore[arg-type]
    assert weights["rare_col"] == 0.0
    assert total >= 0.0


def test_f24_empty_ground_truth_len_zero() -> None:
    matcher = RecordMatcher(
        fields_to_compare=["record_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    preds = [SimpleNamespace(record_id="R1", value="10")]
    rep = matcher.get_detailed_report(preds, [], include_diagnostics=True)  # type: ignore[arg-type]
    assert rep["f1"] == 0.0
    assert rep["precision"] == 0.0
    assert rep["recall"] == 0.0


@pytest.mark.parametrize("mode", ["malformed_json", "error"])
def test_f24_judge_malformed_json_and_error_no_retry_storm(mode: str) -> None:
    judge = StubJudgeLLM(
        mode=mode,
        error_to_raise=RuntimeError("CircuitBreakerError: open"),
    )
    matcher = RecordMatcher(
        fields_to_compare=["entity_label"],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
    )
    p = [SimpleNamespace(entity_label="Aspirin")]
    g = [SimpleNamespace(entity_label="Acetylsalicylic acid")]
    rep = matcher.get_detailed_report(p, g, include_diagnostics=True)  # type: ignore[arg-type]
    assert len(judge.calls) == 1
    if mode == "malformed_json":
        assert rep["judge_parse_failures"] >= 1
    else:
        assert rep["judge_api_errors"] >= 1


def test_f24_evaluate_extractions_rejects_enable_cache_true(tmp_path: Path) -> None:
    ds = build_synthetic_dataset(tmp_path, num_docs=2, include_extracted_json=True)
    with pytest.raises(ValueError):
        evaluate_extractions(
            extracted_dir=ds["extracted_dir"],
            schema_path=ds["schema_path"],
            splits_file=ds["splits_path"],
            gt_variants={"raw": ds["gt_path"]},
            split="test",
            enable_semantic_judge=False,
            require_cache_disabled=True,
            enable_cache=True,
        )

    cached_judge = StubJudgeLLM(enable_cache=True)
    with pytest.raises(ValueError):
        evaluate_extractions(
            extracted_dir=ds["extracted_dir"],
            schema_path=ds["schema_path"],
            splits_file=ds["splits_path"],
            gt_variants={"raw": ds["gt_path"]},
            split="test",
            student_llm=cached_judge,
            enable_semantic_judge=True,
            require_cache_disabled=True,
        )


def test_f24_identical_prefix_value_without_unit_counterpart() -> None:
    judge = StubJudgeLLM(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=["alpha_value", "beta_value", "beta_unit"],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
    )
    p = [SimpleNamespace(alpha_value="10", beta_value="1000", beta_unit="ug/L")]
    g = [SimpleNamespace(alpha_value="20", beta_value="1", beta_unit="mg/L")]
    matcher.get_detailed_report(p, g, include_diagnostics=False)  # type: ignore[arg-type]
    # alpha_value has NO alpha_unit counterpart and numeric mismatch 10 vs 20 should NOT
    # be escalated as unit-dependent just because beta_unit differs!
    if judge.calls:
        assert "alpha_value" not in judge.calls[0]["user_prompt"]


# ============================================================================
# F25: Basket 3 Simplifications (>= 5 cases)
# ============================================================================


def test_f25_empty_rulings_returns_empty_string_no_headers(tmp_path: Path) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    assert store.format_rulings_for_prompt("rows") == ""
    assert store.format_rulings_for_prompt("column:value") == ""
    assert store.format_rulings_for_prompt("all") == ""


def test_f25_agent_llm_none_repair_llm_none_fallback() -> None:
    _, out_cls = _make_simple_output_model()
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[out_cls(records=[{"record_id": "R1"}])],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, agent_llm=None, repair_llm=None)
    res = graph.run("Doc", doc_id="d1")
    assert len(res["extracted_data"].records) == 1


@pytest.mark.parametrize("missing_kind", ["gt", "schema", "prompt"])
def test_f25_cli_dry_run_missing_files_fails_cleanly(
    tmp_path: Path, missing_kind: str
) -> None:
    from ae.semantic_optimization.cli import main as semopt_main

    cfg_dir = build_isolated_config_dir(tmp_path)
    if missing_kind == "gt":
        (tmp_path / "data" / "raw" / "ground_truth.csv").unlink()
    elif missing_kind == "schema":
        (cfg_dir / "schema.yaml").unlink()
    elif missing_kind == "prompt":
        (cfg_dir / "baseline_instruction.txt").unlink()

    rc = semopt_main(["run", "--config", str(cfg_dir), "--dry-run"])
    assert rc != 0


@pytest.mark.parametrize(
    ("conflict_type", "action_type"),
    [
        ("BASELINE_POLICY_CONFLICT", "KEEP_BASELINE"),
        ("BASELINE_POLICY_CONFLICT", "OVERRIDE_BASELINE"),
        ("CONDITIONAL_BRANCH_NEEDED", "GENERALIZE"),
        ("CONDITIONAL_BRANCH_NEEDED", "ADD_CONDITION"),
    ],
)
def test_f25_zero_bracket_tag_leakage_across_conflict_action_types(
    tmp_path: Path, conflict_type: str, action_type: str
) -> None:
    store = RulingsStore(tmp_path / "rulings.json")
    store.add_ruling(
        ExpertRuling(
            conflict_id="c_tag",
            scope="column:value",
            conflict_type=conflict_type,  # type: ignore[arg-type]
            action_type=action_type,  # type: ignore[arg-type]
            decision_text="Clean rule without internal bracket tags.",
        )
    )
    formatted = store.format_rulings_for_prompt("column:value", only_policy_rules=True)
    assert f"[{conflict_type} -> {action_type}]" not in formatted
    assert "->" not in formatted


def test_f25_isolated_history_dir_under_tmp_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from ae.extraction.cli import extract_command
    from ae.extraction.use_case import BatchExtractionResponse

    monkeypatch.chdir(tmp_path)
    offline_api = {
        "provider": "api",
        "model": "mock-offline",
        "api": {
            "max_tokens": 16384,
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "dummy-offline-key",
        },
    }
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_extraction={
            "extraction": {
                "execution": {"save_llm_history": True},
                "model": offline_api,
            }
        },
        extra_syntopt={"syntactic_optimization": {"llm": {"student": offline_api}}},
    )
    agent_path = tmp_path / "data" / "processed" / "agents" / "agent.json"
    agent_path.parent.mkdir(parents=True, exist_ok=True)
    agent_path.write_text('{"metadata": {}}', encoding="utf-8")

    mock_client = MagicMock()
    saved_history_dirs: List[Path] = []
    mock_client.save_history.side_effect = lambda p: saved_history_dirs.append(Path(p))
    monkeypatch.setattr(
        "ae.extraction.client.ExtractionClient.from_settings",
        lambda settings: mock_client,
    )
    monkeypatch.setattr(
        "ae.extraction.cli.DocumentRepository.list_document_keys",
        lambda self: ["doc_01"],
    )
    monkeypatch.setattr(
        "ae.extraction.cli.BatchExtractionUseCase.execute",
        lambda self, req: BatchExtractionResponse(
            success=True,
            extractions_saved=1,
            total_documents=1,
            failed_documents=0,
            output_dir=tmp_path / "data" / "processed" / "extracted",
        ),
    )

    rc = extract_command(["--config", str(cfg_dir), "--agent", str(agent_path)])
    assert rc == 0
    assert len(saved_history_dirs) == 1
    assert "research/experiments/_runtime" not in str(saved_history_dirs[0])
    assert not (
        tmp_path / "research" / "experiments" / "_runtime" / "logs" / "llm" / "extraction"
    ).exists()


# ============================================================================
# F26: R7 "Do Not Touch" & 1A/R8 Safety Invariants (>= 5 cases)
# ============================================================================


def test_f26_sync_interim_gt_splits_raises_if_test_row_mutated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_gt = tmp_path / "raw.csv"
    interim_gt = tmp_path / "interim.csv"
    splits_p = tmp_path / "splits.json"

    splits_p.write_text(
        json.dumps({"train": ["d1"], "val": ["d2"], "test": ["d3"]}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"pdf": "d1.pdf", "value": "new_train"},
            {"pdf": "d2.pdf", "value": "new_val"},
            {"pdf": "d3.pdf", "value": "raw_test"},
        ]
    ).to_csv(raw_gt, index=False)
    pd.DataFrame(
        [
            {"pdf": "d1.pdf", "value": "old_train"},
            {"pdf": "d2.pdf", "value": "old_val"},
            {"pdf": "d3.pdf", "value": "frozen_test"},
        ]
    ).to_csv(interim_gt, index=False)

    # Normal run preserves frozen test row verbatim
    summary = sync_interim_gt_splits(raw_gt, interim_gt, splits_p)
    assert summary["test_rows_count"] == 1
    synced_df = pd.read_csv(interim_gt)
    assert synced_df.loc[synced_df["pdf"] == "d3.pdf", "value"].iloc[0] == "frozen_test"

    # Attempting to sync a split that overlaps with 'test' and mutates a test row must raise
    overlapping_splits = tmp_path / "overlap_splits.json"
    overlapping_splits.write_text(
        json.dumps({"train": ["d1", "d3"], "val": ["d2"], "test": ["d3"]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="invariant violated"):
        sync_interim_gt_splits(raw_gt, interim_gt, overlapping_splits)


def test_f26_record_matcher_normalize_text_case_sensitive() -> None:
    matcher = RecordMatcher(fields_to_compare=["unit"], float_tolerance=0.05)
    assert matcher._normalize_text("Mg") != matcher._normalize_text("mg")
    assert matcher._normalize_text("mg – mL") == matcher._normalize_text("mg - mL")


def test_f26_task_metric_never_returns_diagnostics() -> None:
    task_cfg = {
        "name": "t2_metric",
        "compare_fields": ["entity_label"],
        "field_descriptions": {},
        "field_constraints": {},
        "field_validators": {},
    }
    metric = TaskMetric(task_cfg, float_tolerance=0.05, enable_semantic_judge=False)
    seen_flags: List[bool] = []
    orig_fn = metric.matcher.get_detailed_report

    def _spy(
        preds: Any, gts: Any, *, task_name: Any = None, include_diagnostics: bool = True
    ) -> Any:
        seen_flags.append(include_diagnostics)
        return orig_fn(preds, gts, task_name=task_name, include_diagnostics=include_diagnostics)

    metric.matcher.get_detailed_report = _spy  # type: ignore[method-assign]
    ex = dspy.Example(extracted_data={"records": [{"entity_label": "A"}]})
    pred = dspy.Prediction(extracted_data={"records": [{"entity_label": "A"}]})
    assert metric(ex, pred) == 1.0
    assert seen_flags == [False]


def test_f26_cross_visual_label_consistency_preserves_unrequested_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rdkit")
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    ing_dir = tmp_path / "data" / "interim" / "ingestion"
    art = ArtifactManager("doc_cv", base_dir=ing_dir, parse_visuals_subdir="04_parse_visuals_n1")
    build_synthetic_pdf(tmp_path / "data" / "raw" / "pdf" / "doc_cv.pdf", ["Cross visual page"])

    # Seed unrequested cached visual fig_2 with label "Cmpd 1a" -> SMILES "CCO"
    fig2_path = art.parsed_visuals_dir / "fig_2.json"
    fig2_rec = VisualParseRecord(
        visual_id="fig_2",
        mode="single",
        status="success",
        rendered_markdown="| Label | SMILES |\n| :--- | :--- |\n| **Cmpd 1a** | `CCO` |",
    )
    art.save_json(fig2_path, fig2_rec)
    fig2_bytes_before = fig2_path.read_bytes()
    fig2_mtime_before = fig2_path.stat().st_mtime_ns

    # Seed fig_1 crop + bboxes + manifest so parse_visuals only runs fig_1 ("Cmpd 1a" -> "CCC")
    from PIL import Image

    art.crops_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(art.crops_dir / "fig_1__p1.png")
    art.save_page_bboxes(
        1,
        PageLocalization(page=1, boxes=[VisualBox(id="fig_1", box_2d=[100, 100, 500, 400])]),
    )
    art.save_json(
        art.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(
                    id="fig_1", type="molecular_structure", pages=[1], description="Fig 1"
                ),
                ManifestVisual(
                    id="fig_2", type="molecular_structure", pages=[1], description="Fig 2"
                ),
            ],
            discarded_ids=[],
        ),
    )

    make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "VisualDecomposition": VisualDecomposition(
                mode="single", single_type="molecular_structure"
            ),
            "MolecularParseResult": MolecularParseResult(
                entities=[ChemicalEntity(label="Cmpd 1a", smiles="CCC")]
            ),
        },
    )
    svc = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=tmp_path / "data" / "raw" / "pdf",
        ingestion_dir=ing_dir,
        parse_visuals_subdir="04_parse_visuals_n1",
    )
    records = svc.parse_visuals("doc_cv", ["fig_1"])

    assert "fig_1" in records
    assert fig2_path.read_bytes() == fig2_bytes_before
    assert fig2_path.stat().st_mtime_ns == fig2_mtime_before


def test_f26_protected_agent_sha256_immutable_after_failed_cli(tmp_path: Path) -> None:
    from ae.extraction.cli import extract_command
    from ae.semantic_optimization.cli import main as semopt_main

    before = verify_protected_agent_untouched()
    cfg_dir = build_isolated_config_dir(tmp_path)
    (cfg_dir / "schema.yaml").unlink()

    rc_semopt = semopt_main(["run", "--config", str(cfg_dir), "--dry-run"])
    rc_extract = extract_command(
        ["--config", str(cfg_dir), "--agent", str(tmp_path / "missing_agent.json"), "--dry-run"]
    )
    assert rc_semopt != 0
    assert rc_extract != 0

    after = verify_protected_agent_untouched()
    if PROTECTED_AGENT_PATH.exists():
        assert before == PROTECTED_AGENT_SHA256
        assert after == PROTECTED_AGENT_SHA256
        actual_sha = hashlib.sha256(PROTECTED_AGENT_PATH.read_bytes()).hexdigest()
        assert actual_sha == PROTECTED_AGENT_SHA256
