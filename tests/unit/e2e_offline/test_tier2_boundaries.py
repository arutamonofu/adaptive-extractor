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
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    ChemicalEntity,
    ElementManifestItem,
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



def _seed_valid_stage34_metas(
    artifacts: ArtifactManager,
    cfg: Any = None,
    *,
    visual_domain_profile: Any = None,
    parse_visuals_subdir: str | None = None,
    stage3: bool = True,
    stage4: bool = True,
) -> None:
    """Stamp valid Stage 03/04 metadata for pre-seeded fixtures."""
    if stage3:
        artifacts.write_stage_meta(
            "segment_and_crop_visuals_elements",
            build_stage_fingerprint(
                "segment_and_crop_visuals_elements",
                cfg,
                visual_domain_profile=visual_domain_profile,
            ),
        )
    if stage4:
        artifacts.write_stage_meta(
            "parse_visuals",
            build_stage_fingerprint(
                "parse_visuals",
                cfg,
                visual_domain_profile=visual_domain_profile,
                parse_visuals_subdir=parse_visuals_subdir or artifacts.parse_dir.name,
            ),
        )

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

    _seed_valid_stage34_metas(art)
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
    _seed_valid_stage34_metas(
        art,
        settings.ingestion,
        visual_domain_profile=svc.visual_domain_profile,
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


# ============================================================================
# Fix Batch 1 (BUG-001, BUG-002, BUG-003) Regression Reproducers
# ============================================================================


def test_batch1_bug001_gt_preserves_all_case_and_extension_variants(
    tmp_path: Path,
) -> None:
    from ae.core.storage.ground_truth import load_ground_truth, validate_coverage

    gt_csv = tmp_path / "gt_variants.csv"
    pd.DataFrame(
        [
            {"filename": "Doc1.pdf", "value": "row_a"},
            {"filename": "doc1.pdf", "value": "row_b"},
            {"filename": "Doc1", "value": "row_c"},
            {"filename": "doc1_parsed.md", "value": "row_d"},
            {"filename": "Paper_02.PDF", "value": "row_e"},
            {"filename": "paper_02", "value": "row_f"},
        ]
    ).to_csv(gt_csv, index=False)

    gt_data = load_ground_truth(gt_csv, lambda r: {"value": r["value"]})
    assert set(gt_data.keys()) == {"doc1", "paper_02"}
    assert [rec["value"] for rec in gt_data["doc1"]] == [
        "row_a",
        "row_b",
        "row_c",
        "row_d",
    ]
    assert [rec["value"] for rec in gt_data["paper_02"]] == ["row_e", "row_f"]

    cov = validate_coverage(gt_data, ["doc1.pdf", "paper_02.pdf"])
    assert cov["total_records"] == 6
    assert cov["coverage_percentage"] == 100.0


def test_batch1_bug002_splits_dedup_overlap_case_and_json_validation(
    tmp_path: Path,
) -> None:
    import random

    from ae.core.exceptions import InvalidDataFormatError
    from ae.core.storage.splits import (
        create_random_split,
        load_all_splits,
        load_split,
        load_split_ordered,
        validate_splits,
    )

    # 1. Deduplication + normalization + non-mutation of global random state
    random.seed(999)
    expected_next = random.random()
    random.seed(999)
    split_res = create_random_split(
        ["Doc1.pdf", "doc1", "doc1_parsed.md", "doc2.pdf", "doc3", "doc4"],
        train_ratio=0.5,
        seed=1,
    )
    assert random.random() == expected_next
    assert split_res["train"] & split_res["test"] == set()
    assert split_res["train"] | split_res["test"] == {"doc1", "doc2", "doc3", "doc4"}

    # 2. validate_splits detects overlaps (including uppercase "TEST") and normalizes keys
    leak_res = validate_splits(
        {"train": {"Doc1.pdf"}, "TEST": {"doc1.pdf"}},
        ["doc1.pdf"],
    )
    assert leak_res["train"]["missing"] == []
    assert leak_res["TEST"]["missing"] == []
    assert leak_res["train"]["overlap"] == ["doc1"]
    assert leak_res["TEST"]["overlap"] == ["doc1"]
    assert leak_res["train"]["valid"] is False
    assert leak_res["TEST"]["valid"] is False

    clean_res = validate_splits(
        {"train": {"Doc1.pdf"}, "TEST": {"Doc2.pdf"}},
        ["doc1.pdf", "doc2.pdf"],
    )
    assert clean_res["train"]["valid"] is True
    assert clean_res["TEST"]["valid"] is True
    assert clean_res["train"]["overlap"] == []
    assert clean_res["train"]["missing"] == []

    # 3. Case-insensitive "TEST" lookup in load_split / load_split_ordered
    splits_path = tmp_path / "splits_upper.json"
    splits_path.write_text(
        json.dumps({"train": ["d1.pdf"], "TEST": ["d2.pdf", "D2.PDF"]}),
        encoding="utf-8",
    )
    assert load_split(splits_path, "test") == {"d2"}
    assert load_split_ordered(splits_path, "test") == ["d2"]

    # 4. Invalid JSON top-level or split value types raise InvalidDataFormatError
    bad_list_path = tmp_path / "bad_list.json"
    bad_list_path.write_text("[]", encoding="utf-8")
    with pytest.raises(InvalidDataFormatError):
        load_all_splits(bad_list_path)
    with pytest.raises(InvalidDataFormatError):
        load_split_ordered(bad_list_path, "train")

    bad_null_path = tmp_path / "bad_null.json"
    bad_null_path.write_text(json.dumps({"train": None}), encoding="utf-8")
    with pytest.raises(InvalidDataFormatError):
        load_all_splits(bad_null_path)
    with pytest.raises(InvalidDataFormatError):
        load_split_ordered(bad_null_path, "train")


def test_batch1_bug003_manifest_md_ignores_stale_stage04_and_parser_uses_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.ingestion.parsers.gemini.parser import GeminiParser
    from ae.ingestion.parsers.gemini.stages.render_markdown import (
        assemble_manifest_markdown,
        run_render_manifest,
    )

    ing_dir = tmp_path / "ingestion"
    art = ArtifactManager(
        "doc_b1",
        base_dir=ing_dir,
        parse_visuals_subdir="04_parse_visuals_n1",
    )
    art.save_json(
        art.parsed_visuals_dir / "Fig_1.json",
        VisualParseRecord(
            visual_id="Fig_1",
            mode="single",
            status="failed",
            rendered_markdown="*[Parsing failed]*",
        ),
    )
    art.save_json(
        art.parsed_visuals_dir / "Fig_2.json",
        VisualParseRecord(
            visual_id="Fig_2",
            mode="single",
            status="partial",
            rendered_markdown="| C |\n| :--- |\n| STALE_PARTIAL |",
        ),
    )
    art.save_json(
        art.parsed_visuals_dir / "Fig_3.json",
        VisualParseRecord(
            visual_id="Fig_3",
            mode="single",
            status="success",
            rendered_markdown="OLD_DISCARDED_CACHE",
        ),
    )
    art.save_json(
        art.parsed_visuals_dir / "Fig_4.json",
        VisualParseRecord(
            visual_id="Fig_4",
            mode="single",
            status="success",
            rendered_markdown="STALE_SUCCESS_CACHE",
        ),
    )

    manifest = Manifest(
        visuals=[
            ManifestVisual(id="Fig_1", type="table", pages=[1], description="Table 1"),
            ManifestVisual(id="Fig_2", type="table", pages=[1], description="Table 2"),
            ManifestVisual(id="Fig_4", type="table", pages=[2], description="Table 4"),
        ],
        discarded_ids=["Fig_3"],
    )
    raw_md = (
        '<visual id="Fig_1">Table 1</visual>\n\n'
        '<visual id="Fig_2">Table 2</visual>\n\n'
        '<visual id="Fig_3">Photo caption</visual>\n\n'
        '<visual id="Fig_4">Table 4</visual>'
    )
    art.save_json(
        art.placeholders_json_path,
        [
            {"id": "Fig_1", "caption": "Table 1", "page": 1},
            {"id": "Fig_2", "caption": "Table 2", "page": 1},
            {"id": "Fig_3", "caption": "Photo caption", "page": 1},
            {"id": "Fig_4", "caption": "Table 4", "page": 2},
        ],
    )

    manifest_md = run_render_manifest(raw_md, manifest, art)
    saved_manifest = art.manifest_enriched_text_path.read_text(encoding="utf-8")
    assert manifest_md == saved_manifest
    for stale_marker in (
        "*[Parsing failed]*",
        "STALE_PARTIAL",
        "OLD_DISCARDED_CACHE",
        "STALE_SUCCESS_CACHE",
    ):
        assert stale_marker not in saved_manifest
    assert '<visual id="Fig_3"' not in saved_manifest
    assert "Photo caption" in saved_manifest
    assert '<visual id="Fig_1" type="table">' in saved_manifest

    # Optional include_cached_parses=True must still exclude failed & discarded visuals
    opt_md = assemble_manifest_markdown(
        raw_md,
        manifest,
        {"Fig_1": "Table 1", "Fig_2": "Table 2", "Fig_3": "Photo caption", "Fig_4": "Table 4"},
        art,
        include_cached_parses=True,
    )
    assert "*[Parsing failed]*" not in opt_md
    assert "OLD_DISCARDED_CACHE" not in opt_md
    assert "STALE_PARTIAL" in opt_md
    assert "STALE_SUCCESS_CACHE" in opt_md

    # GeminiParser.parse() and parse_batch() must pass execution.parse_visuals_subdir
    pdf_path = build_synthetic_pdf(tmp_path / "doc_p.pdf", ["Page 1 text"])
    stale_n1 = ing_dir / "doc_p" / "04_parse_visuals_n1" / "visuals" / "Fig_1.json"
    stale_n1.parent.mkdir(parents=True, exist_ok=True)
    stale_n1.write_text('{"visual_id": "Fig_1", "status": "success"}', encoding="utf-8")

    monkeypatch.setattr(GeminiParser, "_resolve_api_key", staticmethod(lambda: "dummy"))
    cfg_sync = IngestionConfig(
        ingestion_dir=ing_dir,
        execution=ExecutionConfig(
            parse_visuals_subdir="04_parse_visuals_n1",
            overwrite=True,
            use_batch_api=False,
            silent_error_guard=False,
        ),
    )
    import contextlib

    parser_sync = GeminiParser(cfg_sync)
    parser_sync._client = SimpleNamespace(
        doc_scope=lambda _d: contextlib.nullcontext(),
        get_all_stage_usage=lambda: {},
        get_scope_counters=lambda: {},
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.run_parse_text",
        lambda *_a, **_kw: ("Clean body text.", []),
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.run_render_pages_with_visuals",
        lambda *_a, **_kw: set(),
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.run_manifest_visuals",
        lambda *_a, **_kw: Manifest(visuals=[], discarded_ids=[]),
    )
    out_sync = parser_sync.parse(pdf_path)
    assert "Clean body text." in out_sync
    assert not stale_n1.exists()
    assert not (ing_dir / "doc_p" / "04_parse_visuals").exists()

    # Re-seed stale file in custom subdir and verify parse_batch() invalidates it cleanly
    stale_n1.parent.mkdir(parents=True, exist_ok=True)
    stale_n1.write_text('{"visual_id": "Fig_1", "status": "success"}', encoding="utf-8")
    cfg_batch = IngestionConfig(
        ingestion_dir=ing_dir,
        execution=ExecutionConfig(
            parse_visuals_subdir="04_parse_visuals_n1",
            overwrite=True,
            use_batch_api=True,
            silent_error_guard=False,
        ),
    )
    parser_batch = GeminiParser(cfg_batch)
    parser_batch._client = SimpleNamespace(
        doc_scope=lambda _d: contextlib.nullcontext(),
        run_batch_requests=lambda specs, **_kw: {},
        delete_file=lambda _h: None,
        get_all_stage_usage=lambda: {},
        get_scope_counters=lambda: {},
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.build_parse_text_batch_specs",
        lambda *_a, **_kw: ([], [], tmp_path / "no_tmp"),
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.assemble_parse_text_chunks",
        lambda *_a, **_kw: ("Batch clean body.", []),
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.build_manifest_visuals_batch_spec",
        lambda *_a, **_kw: None,
    )
    out_batch = parser_batch.parse_batch([pdf_path])
    assert "Batch clean body." in out_batch[pdf_path.resolve()]
    assert not stale_n1.exists()
    assert not (ing_dir / "doc_p" / "04_parse_visuals").exists()


def test_batch3_bug010_missing_key_file_fails_and_audit_key_recovers(tmp_path: Path) -> None:
    from ae.core.evaluation.hitl_audit import (
        apply_audit_verdicts,
        build_blind_audit_queue,
        load_audit_verdicts_and_keys,
        save_blind_audit_queue,
    )
    from ae.core.evaluation.runner import main as evaluate_main

    report = {
        "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
        "split": "test",
        "doc_ids": ["doc_1"],
        "slices": {},
        "variants": {
            "post_audit": {
                "overall": {
                    "doc_ids": ["doc_1"],
                    "doc_count": 1,
                    "total_gts": 1,
                    "total_preds": 1,
                    "semantic_micro_f1": 0.0,
                    "semantic_macro_f1": 0.0,
                    "strict_micro_f1": 0.0,
                    "strict_macro_f1": 0.0,
                    "per_field_f1": {"organism": 0.0},
                    "strict_per_field_f1": {"organism": 0.0},
                },
                "slices": {},
                "per_doc": {
                    "doc_1": {
                        "semantic_f1": 0.0,
                        "semantic_precision": 0.0,
                        "semantic_recall": 0.0,
                        "strict_f1": 0.0,
                        "strict_precision": 0.0,
                        "strict_recall": 0.0,
                        "gts": 1,
                        "preds": 1,
                        "tp": 0,
                        "fp": 1,
                        "fn": 1,
                        "fields": {"organism": 0.0},
                        "strict_fields": {"organism": 0.0},
                        "field_correct": {"organism": 0},
                        "field_total": {"organism": 1},
                        "strict_field_correct": {"organism": 0},
                        "strict_field_total": {"organism": 1},
                        "diagnostics": {},
                        "pair_results": [
                            {
                                "status": "field_mismatch",
                                "pred_index": 0,
                                "gt_index": 0,
                                "pred": {"organism": "E. coli"},
                                "gold": {"organism": "B. subtilis"},
                                "matched_fields": [],
                                "strict_matched_fields": [],
                                "soft_matched_fields": [],
                                "soft_match_details": {},
                                "mismatched_fields": {
                                    "organism": {
                                        "reason": "value_mismatch",
                                        "pred": "E. coli",
                                        "gold": "B. subtilis",
                                        "judge_evaluated": True,
                                    }
                                },
                                "judge_reasoning": {},
                                "diagnostic_tag": None,
                            }
                        ],
                    }
                },
            }
        },
    }
    frozen_path = tmp_path / "eval.json"
    frozen_path.write_text(json.dumps(report), encoding="utf-8")

    queue = build_blind_audit_queue(report)
    _, key_path = save_blind_audit_queue(queue, tmp_path / "audit_queue.json")
    renamed = tmp_path / "audit_queue_reviewed.json"
    reviewed_items = [{**it, "verdict": "YES"} for it in queue["items"]]
    renamed.write_text(
        json.dumps({"schema_version": 1, "items": reviewed_items}), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError):
        load_audit_verdicts_and_keys(renamed)
    with pytest.raises(ValueError):
        apply_audit_verdicts(report, reviewed_items)

    out_json = tmp_path / "audited.json"
    assert (
        evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--apply-audit-verdicts",
                str(renamed),
                "--output-json",
                str(out_json),
            ]
        )
        == 1
    )
    assert not out_json.exists()

    assert (
        evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--apply-audit-verdicts",
                str(renamed),
                "--audit-key",
                str(key_path),
                "--output-json",
                str(out_json),
            ]
        )
        == 0
    )
    audited = json.loads(out_json.read_text(encoding="utf-8"))
    assert audited["variants"]["post_audit"]["overall"]["audited_micro_f1"] == pytest.approx(1.0)


def test_batch3_bug011_unmatched_row_na_nan_dict_parity() -> None:
    from ae.core.evaluation.hitl_audit import apply_audit_verdicts, build_blind_audit_queue

    class _Row(BaseModel):
        compound_id: Any = None
        target_relation: Any = None
        bacteria: Any = None
        nan_field: Any = None
        dict_field: Any = None

    fields = ["compound_id", "target_relation", "bacteria", "nan_field", "dict_field"]
    fp_row = _Row(
        compound_id="C1",
        target_relation="-",
        bacteria="N/A",
        nan_field=float("nan"),
        dict_field={"a": None, "b": {"c": ""}},
    )
    matcher = RecordMatcher(
        fields_to_compare=fields, float_tolerance=0.05, enable_semantic_judge=False
    )
    eval_fp = matcher.evaluate_pairs([fp_row], [], task_name="t", include_diagnostics=False)
    assert eval_fp["fp"] == 2  # bacteria="N/A" is normalized as missing

    report = {
        "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
        "split": "test",
        "doc_ids": ["doc_1"],
        "slices": {},
        "variants": {
            "post_audit": {
                "overall": {
                    "doc_ids": ["doc_1"],
                    "doc_count": 1,
                    "total_gts": 0,
                    "total_preds": 1,
                    "semantic_micro_f1": 0.0,
                    "semantic_macro_f1": 0.0,
                    "strict_micro_f1": 0.0,
                    "strict_macro_f1": 0.0,
                    "per_field_f1": {f: 1.0 for f in fields},
                    "strict_per_field_f1": {f: 1.0 for f in fields},
                },
                "slices": {},
                "per_doc": {
                    "doc_1": {
                        "semantic_f1": 0.0,
                        "semantic_precision": 0.0,
                        "semantic_recall": 0.0,
                        "strict_f1": 0.0,
                        "strict_precision": 0.0,
                        "strict_recall": 0.0,
                        "gts": 0,
                        "preds": 1,
                        "tp": 0,
                        "fp": eval_fp["fp"],
                        "fn": 0,
                        "fields": {f: 1.0 for f in fields},
                        "strict_fields": {f: 1.0 for f in fields},
                        "field_correct": {f: 0 for f in fields},
                        "field_total": dict(eval_fp["field_total"]),
                        "strict_field_correct": {f: 0 for f in fields},
                        "strict_field_total": dict(eval_fp["field_total"]),
                        "diagnostics": {},
                        "pair_results": [
                            {
                                "status": "fp",
                                "pred_index": 0,
                                "gt_index": None,
                                "pred": fp_row.model_dump(),
                                "gold": None,
                                "matched_fields": [],
                                "strict_matched_fields": [],
                                "soft_matched_fields": [],
                                "soft_match_details": {},
                                "mismatched_fields": {},
                                "judge_reasoning": {},
                                "diagnostic_tag": None,
                            }
                        ],
                    }
                },
            }
        },
    }
    queue = build_blind_audit_queue(report, include_unmatched_rows=True)
    loc = next(iter(queue["key_map"].values()))
    assert set(loc["row_fields"]) == {"compound_id", "target_relation"}
    updated = apply_audit_verdicts(
        report, [{**queue["items"][0], "verdict": "YES"}], key_map=queue["key_map"]
    )
    doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
    assert doc["audited_fp"] == 0
    assert all(doc["audited_field_total"][f] == 0 for f in fields)


# ============================================================================
# Fix Batch 4 (P1): BUG-013 .. BUG-017 Regression Boundaries
# ============================================================================


def test_batch4_bug013_compute_when_guard_polarity() -> None:
    pytest.importorskip("simpleeval")
    from ae.core.schema.quantity_validators import validate_compute_expression

    for temp_val in (None, "", ">50", "10 ± 3"):
        res = validate_compute_expression(
            80,
            when="temperature > 100",
            expression="yield_pct < 50",
            record={"temperature": temp_val, "yield_pct": 80},
        )
        assert res.valid is True

    # Holding guard still enforces expression
    res_fail = validate_compute_expression(
        80,
        when="temperature > 100",
        expression="yield_pct < 50",
        record={"temperature": 150, "yield_pct": 80},
    )
    assert res_fail.valid is False


def test_batch4_bug014_max_retries_zero_and_ollama_no_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    from ae.core.config.llm_settings import ApiConfig, LLMInstanceConfig, OllamaConfig
    from ae.core.llm.provider import OllamaLM, OpenRouterLM, create_lm

    or_cfg = LLMInstanceConfig(
        provider="api",
        model="google/gemma-4-31b-it",
        timeout=30,
        max_retries=0,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=1.0,
        enable_cache=False,
        api=ApiConfig(max_tokens=128, api_key="sk-or-test"),
    )
    ol_cfg = LLMInstanceConfig(
        provider="ollama",
        model="llama3",
        timeout=30,
        max_retries=0,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=1.0,
        enable_cache=False,
        ollama=OllamaConfig(
            num_ctx=1024,
            num_predict=128,
            repeat_penalty=1.0,
            repeat_last_n=64,
            stream=False,
            ollama_base_url="http://localhost:11434",
        ),
    )

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload
            self.status_code = 200

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

        def iter_lines(self) -> list[bytes]:
            return [json.dumps(self._payload).encode("utf-8")]

    calls: list[str] = []

    def _fake_post(url: str, **_kw: Any) -> _FakeResp:
        calls.append(url)
        if "ollama" in url or "11434" in url:
            return _FakeResp({"message": {"content": "ol-ok"}, "done": True})
        return _FakeResp({"choices": [{"message": {"content": "or-ok"}}]})

    monkeypatch.setattr(requests, "post", _fake_post)

    lm_or = create_lm(or_cfg, enable_circuit_breaker=False)
    assert isinstance(lm_or, OpenRouterLM)
    assert lm_or("hi") == ["or-ok"]

    lm_ol = create_lm(ol_cfg, enable_circuit_breaker=False)
    assert isinstance(lm_ol, OllamaLM)
    assert lm_ol("hi") == ["ol-ok"]
    assert len(calls) == 2


def test_batch4_bug015_gemini_lm_timeout_multiple_system_and_none_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from google.genai import types as genai_types
    from pydantic import SecretStr

    from ae.core.config.llm_settings import GeminiInstanceConfig, LLMInstanceConfig
    from ae.core.llm.provider import GeminiLM

    cfg = LLMInstanceConfig(
        provider="gemini",
        model="gemini-2.5-flash",
        gemini=GeminiInstanceConfig(api_key=SecretStr("gem-key")),
        timeout=45,
        max_retries=1,
        temperature=0.0,
        top_p=1.0,
        enable_cache=False,
    )
    parts = [
        genai_types.Part(function_call=genai_types.FunctionCall(name="fn", args={})),
        genai_types.Part(thought=True, text="secret thought"),
        genai_types.Part.from_text(text="visible"),
    ]
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))],
        usage_metadata=None,
    )
    mock_ctor = MagicMock(return_value=fake_client)
    monkeypatch.setattr("google.genai.Client", mock_ctor)

    lm = GeminiLM(cfg)
    assert mock_ctor.call_args.kwargs["http_options"].timeout == 45000

    out = lm(
        [
            {"role": "system", "content": "System A"},
            {"role": "system", "content": "System B"},
            {"role": "user", "content": "User prompt"},
        ]
    )
    assert out == ["visible"]
    assert (
        fake_client.models.generate_content.call_args.kwargs["config"].system_instruction
        == "System A\n\nSystem B"
    )


def test_batch4_bug016_api_key_routing_api_null_and_tier4a(monkeypatch: pytest.MonkeyPatch) -> None:
    from ae.core.config.llm_settings import ApiConfig, ConfigurableModelSpec
    from ae.core.config.loader import _apply_api_keys
    from ae.core.config.optimization_settings import SemanticOptimizationConfig

    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-y")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-z")

    data = {
        "extraction": {
            "model": {
                "provider": "api",
                "model": "google/gemma-4-31b-it",
                "api": {"max_tokens": 256},
            },
            "execution": {
                "agent_llm": {
                    "provider": "api",
                    "model": "deepseek/deepseek-v3.2",
                    "api": None,
                }
            },
        }
    }
    _apply_api_keys(data)
    assert data["extraction"]["model"]["api"]["api_key"] == "sk-or-y"
    assert data["extraction"]["execution"]["agent_llm"]["api"]["api_key"] == "sk-or-y"

    sem_cfg = SemanticOptimizationConfig(
        tier_4a_model=ConfigurableModelSpec(
            provider="api",
            model="gpt-4o",
            api=ApiConfig(max_tokens=512, base_url="https://api.openai.com/v1"),
        )
    )
    resolved = sem_cfg.get_tier_4a_llm_config()
    assert resolved is not None and resolved.api is not None
    assert resolved.api.api_key.get_secret_value() == "sk-openai-x"


def test_batch4_bug017_migrations_preserve_meta_and_gt_columns(tmp_path: Path) -> None:
    from ae.core.schema.config import RowConverterConfig
    from ae.core.storage.migrations import (
        AgentMigrator,
        GroundTruthMigrator,
        migrate_all_agents,
        migrate_all_ground_truth,
    )

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (agents_dir / "agent_1.json").write_text(json.dumps({"dspy": {}}), encoding="utf-8")
    meta_file = agents_dir / "agent_1.meta.json"
    meta_file.write_text(json.dumps({"model_version": "v1"}), encoding="utf-8")
    (agents_dir / "corrupt.json").write_text("{bad", encoding="utf-8")

    assert AgentMigrator().needs_migration(agents_dir / "missing.json") is False
    assert AgentMigrator().needs_migration(agents_dir / "corrupt.json") is False
    reports = migrate_all_agents(agents_dir, dry_run=False)
    assert not (agents_dir / "agent_1.meta.json.bak").exists()
    assert all(not r["path"].endswith(".meta.json") for r in reports)

    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    gt_csv = gt_dir / "dataset.csv"
    pd.DataFrame(
        [{"doi": "10.1/a", "compound_id": "C1", "mic": "2.0", "aux": "note"}]
    ).to_csv(gt_csv, index=False)

    schema = SchemaConfig(
        name="t2",
        fields={
            "compound_id": FieldSpec(type=str, description="ID"),
            "mic_value": FieldSpec(type=str, description="MIC"),
        },
        compare_fields=["compound_id"],
        row_converter=RowConverterConfig(mapping={"mic_value": ["mic"]}),
    )
    migrator = GroundTruthMigrator(schema_config=schema)
    gt_reports = migrate_all_ground_truth(gt_dir, dry_run=False, migrator=migrator)
    assert gt_reports[0]["action"] == "skip"
    assert list(pd.read_csv(gt_csv).columns) == ["doi", "compound_id", "mic", "aux"]


# ============================================================================
# Fix Batch 5 (P1): BUG-018 .. BUG-023 Regression Boundaries
# ============================================================================


def test_batch5_bug018_engine_api_lazy_gemini_key_and_openrouter_key_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.ingestion.parsers import get_parser
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    for var in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-only")

    cfg = IngestionConfig.model_validate(
        {
            "ingestion_dir": str(tmp_path / "ingest"),
            "stages": {
                "parse_text": {
                    "model": {
                        "provider": "api",
                        "model": "z-ai/glm-5.3-flash",
                    }
                }
            },
        }
    )
    assert cfg.engine == "gemini"
    parser_from_engine = get_parser(cfg.engine, cfg)
    parser_from_api = get_parser("api", cfg)
    assert isinstance(parser_from_engine, GeminiParser)
    assert isinstance(parser_from_api, GeminiParser)

    svc = VisualParsingService(
        config=cfg, ingestion_dir=tmp_path / "ingest", pdf_dir=tmp_path / "pdfs"
    )
    assert svc.client is not None

    seen_auths: list[tuple[str, str]] = []

    def _fake_post(url: str, **kwargs: Any) -> SimpleNamespace:
        seen_auths.append((url, kwargs["headers"]["Authorization"]))
        return SimpleNamespace(
            status_code=200,
            text="ok",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"finish_reason": "stop", "message": {"content": "or-text"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _fake_post)
    out = parser_from_api.client.generate_text(
        ["Hello"], stage_name="parse_text", model="z-ai/glm-5.3-flash", provider="api"
    )
    assert out == "or-text"
    assert seen_auths[-1] == ("https://openrouter.ai/api/v1/chat/completions", "Bearer sk-or-only")

    # With both OPENROUTER_API_KEY and OPENAI_API_KEY set, OpenAI base_url selects OPENAI_API_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-direct")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://api.openai.com/v1")
    out_openai = parser_from_api.client.generate_text(
        ["Hello"], stage_name="parse_text", model="gpt-4o", provider="api"
    )
    assert out_openai == "or-text"
    assert seen_auths[-1] == (
        "https://api.openai.com/v1/chat/completions",
        "Bearer sk-openai-direct",
    )

    # Lazy GEMINI_API_KEY check: only raised when Gemini SDK is actually invoked
    monkeypatch.setattr(
        "ae.core.config.settings.Settings.load",
        classmethod(
            lambda cls, **_kw: SimpleNamespace(
                gemini_api_key=None,
                openrouter_api_key=None,
                openai_api_key=None,
                anthropic_api_key=None,
            )
        ),
    )
    with pytest.raises(EnvironmentError, match="GEMINI_API_KEY"):
        parser_from_api.client.generate_text(["Hello"], stage_name="parse_text", provider="gemini")


def test_batch5_bug019_batch_api_openrouter_routing_model_grouping_jsonl_key_and_billing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import GeminiParserConfig
    from ae.ingestion.parsers.gemini.client import BatchRequestSpec, GeminiClient
    from ae.ingestion.parsers.gemini.schemas import Manifest

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-batch")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-batch")

    class _DummyOut(BaseModel):
        value: str

    # 1. Mixed provider spec routing: provider="api" must NOT be sent to Gemini batches.create
    or_posts: list[dict[str, Any]] = []

    def _fake_post(url: str, **kwargs: Any) -> SimpleNamespace:
        or_posts.append(kwargs["json"])
        return SimpleNamespace(
            status_code=200,
            text="ok",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"visuals": [], "discarded_ids": []})},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _fake_post)
    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace())

    client = GeminiClient(
        GeminiParserConfig(max_retries=1, retry_delay=0.0), api_key="sk-gem-batch"
    )

    created_jobs: list[tuple[str, list[Any]]] = []

    def _fake_batches_create(*, model: str, src: list[Any], config: Any) -> SimpleNamespace:
        created_jobs.append((model, src))
        return SimpleNamespace(
            name=f"jobs/{len(created_jobs)}",
            state="JOB_STATE_SUCCEEDED",
            dest=SimpleNamespace(
                inlined_responses=None,
                file_name=f"files/out_{len(created_jobs)}",
            ),
        )

    def _fake_files_download(*, file: str) -> bytes:
        if file == "files/out_1":
            # Reordered rows + k_missing omitted; k_empty has empty text for response_schema
            rows = [
                {
                    "key": "k_empty",
                    "response": {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {"parts": [{"text": "   "}]},
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 1000,
                            "candidatesTokenCount": 200,
                            "totalTokenCount": 1200,
                        },
                    },
                },
                {
                    "key": "k_a2",
                    "response": {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {"parts": [{"text": "second"}]},
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 1_000_000,
                            "candidatesTokenCount": 1_000_000,
                            "totalTokenCount": 2_000_000,
                        },
                    },
                },
                {
                    "key": "k_a1",
                    "response": {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {"parts": [{"text": "first"}]},
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 100,
                            "candidatesTokenCount": 50,
                            "totalTokenCount": 150,
                        },
                    },
                },
            ]
        else:
            rows = [
                {
                    "key": "k_b1",
                    "response": {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {"parts": [{"text": "pro-out"}]},
                            }
                        ]
                    },
                }
            ]
        return ("\n".join(json.dumps(r) for r in rows)).encode("utf-8")

    client._client = SimpleNamespace(
        batches=SimpleNamespace(create=_fake_batches_create),
        files=SimpleNamespace(download=_fake_files_download),
    )

    specs = [
        BatchRequestSpec(
            key="k_or",
            contents=["classify"],
            stage_name="classify",
            model="z-ai/glm-5.3-flash",
            provider="api",
            response_schema=Manifest,
        ),
        BatchRequestSpec(
            key="k_a1",
            contents=["a1"],
            stage_name="parse_text",
            model="gemini-2.5-flash",
            provider="gemini",
        ),
        BatchRequestSpec(
            key="k_b1",
            contents=["b1"],
            stage_name="parse_text",
            model="gemini-2.5-pro",
            provider="gemini",
        ),
        BatchRequestSpec(
            key="k_a2",
            contents=["a2"],
            stage_name="parse_text",
            model="gemini-2.5-flash",
            provider="gemini",
        ),
        BatchRequestSpec(
            key="k_missing",
            contents=["miss"],
            stage_name="parse_text",
            model="gemini-2.5-flash",
            provider="gemini",
        ),
        BatchRequestSpec(
            key="k_empty",
            contents=["empty"],
            stage_name="classify",
            model="gemini-2.5-flash",
            provider="gemini",
            response_schema=_DummyOut,
        ),
    ]
    res = client.run_batch_requests(specs)

    assert len(or_posts) == 1
    assert or_posts[0]["model"] == "z-ai/glm-5.3-flash"
    assert isinstance(res["k_or"].parsed, Manifest)

    # Model grouping: 2 separate batches.create calls (flash vs pro)
    assert [m for m, _ in created_jobs] == ["gemini-2.5-flash", "gemini-2.5-pro"]
    # Key matching despite JSONL permutation and missing row
    assert res["k_a1"].text == "first"
    assert res["k_a2"].text == "second"
    assert res["k_b1"].text == "pro-out"
    assert res["k_missing"].error is not None
    # Empty text with response_schema must be marked as error
    assert res["k_empty"].error is not None
    assert res["k_empty"].error_type == "GeminiEmptyResponseError"

    # Batch API 50% discount check on gemini-2.5-flash ($0.30/1M in + $2.50/1M out = $2.80 standard
    # -> $1.40 batch)
    from ae.core.llm.pricing import compute_usage_cost

    std_cost = compute_usage_cost(
        "gemini-2.5-flash",
        {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
        reasoning_included_in_output=False,
    )
    assert std_cost is not None and std_cost > 0
    flash_usage = client.get_all_stage_usage()["parse_text"]
    assert flash_usage.cost_usd < std_cost * 0.6


def test_batch5_bug020_openrouter_finish_reason_json_extract_none_part_max_retries_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from ae.core.config.optimization_settings import GeminiParserConfig
    from ae.core.exceptions import GeminiMaxTokensError, GeminiSafetyError
    from ae.ingestion.parsers.gemini.client import GeminiClient

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-20")
    monkeypatch.setattr("google.genai.Client", lambda **_kw: SimpleNamespace())

    class _Item(BaseModel):
        a: int

    # _extract_first_json must strip trailing text and skip preamble [1]
    assert GeminiClient._extract_first_json('{"a": 1}\nDone.') == '{"a": 1}'
    assert GeminiClient._extract_first_json('See [1]: {"a": 1}\nDone.') == '{"a": 1}'

    client = GeminiClient(
        GeminiParserConfig(max_retries=0, retry_delay=0.0),
        api_key="sk-gem-20",
    )

    # _call_with_retry with max_retries=0 must execute 1 attempt
    gen_calls = 0

    def _fake_generate_content(**_kw: Any) -> SimpleNamespace:
        nonlocal gen_calls
        gen_calls += 1
        return SimpleNamespace(text="ok", candidates=[], usage_metadata=None)

    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=_fake_generate_content)
    )
    resp = client._call_with_retry("gemini-2.5-flash", ["hi"], None)
    assert resp.text == "ok"
    assert gen_calls == 1

    # finish_reason == "length" -> GeminiMaxTokensError
    def _post_length(url: str, **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=200,
            text="len",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"finish_reason": "length", "message": {"content": '{"a": 1'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            },
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _post_length)
    with pytest.raises(GeminiMaxTokensError):
        client.generate_structured(["hi"], _Item, stage_name="classify", model="m", provider="api")

    # finish_reason == "content_filter" -> GeminiSafetyError
    def _post_safety(url: str, **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=200,
            text="safety",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"finish_reason": "content_filter", "message": {"content": ""}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
            },
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _post_safety)
    with pytest.raises(GeminiSafetyError):
        client.generate_text(["hi"], stage_name="parse_text", model="m", provider="api")

    # part.text=None + preamble JSON + invalid bool/NaN cost + thinking_level forwarding
    seen_payloads: list[dict[str, Any]] = []

    def _post_multipart(url: str, **kwargs: Any) -> SimpleNamespace:
        seen_payloads.append(kwargs["json"])
        return SimpleNamespace(
            status_code=200,
            text="ok",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": [
                                {"type": "text", "text": None},
                                {"type": "text", "text": 'See [1]: {"a": 42}\nDone.'},
                            ]
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                    "cost": True,
                },
            },
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _post_multipart)
    parsed = client.generate_structured(
        ["hi"],
        _Item,
        stage_name="classify",
        model="m",
        provider="api",
        thinking_level="medium",
    )
    assert parsed.a == 42
    assert "reasoning" in seen_payloads[-1]

    # Non-retryable 401 must fail immediately without retrying even when max_retries=3
    client_retry = GeminiClient(
        GeminiParserConfig(max_retries=3, retry_delay=0.01),
        api_key="sk-gem-20",
    )
    post_count_401 = 0

    def _post_401(url: str, **kwargs: Any) -> SimpleNamespace:
        nonlocal post_count_401
        post_count_401 += 1
        req = httpx.Request("POST", url)
        resp_obj = httpx.Response(401, request=req, text="Unauthorized")
        return SimpleNamespace(
            status_code=401,
            text="Unauthorized",
            request=req,
            raise_for_status=lambda: resp_obj.raise_for_status(),
            json=lambda: {},
        )

    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _post_401)
    with pytest.raises(httpx.HTTPStatusError):
        client_retry.generate_text(["hi"], stage_name="parse_text", model="m", provider="api")
    assert post_count_401 == 1


def test_batch5_bug021_pymupdf_crop_oob_nonzero_origin_upscale_disabled_and_page_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf as fitz

    from ae.core.config.optimization_settings import CropConfig, CropUpscaleConfig, IngestionConfig
    from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
        _compute_target_dpi,
        compute_crop_rect_and_dpi,
        crop_elements,
        run_crop_visuals,
    )

    # 1. Non-zero page_rect origin (CropBox offset)
    offset_rect = fitz.Rect(100, 100, 700, 900)  # w=600, h=800
    crop_cfg = CropConfig(
        padding_ratio=0.0,
        base_dpi=300,
        upscale=CropUpscaleConfig(enabled=False, min_long_side_px=2000, max_dpi=1200),
    )
    clip, dpi = compute_crop_rect_and_dpi([100, 100, 300, 300], offset_rect, crop_cfg)
    assert clip.x0 == pytest.approx(100 + 60)
    assert clip.y0 == pytest.approx(100 + 80)
    assert clip.x1 == pytest.approx(100 + 180)
    assert clip.y1 == pytest.approx(100 + 240)
    assert dpi == 300

    # 2. _compute_target_dpi respects upscale.enabled=False
    assert _compute_target_dpi(fitz.Rect(0, 0, 50, 50), crop_cfg, default_base_dpi=400) == 300

    # 3. OOB / zero-area / inverted boxes never yield empty clip or crash pix.save()
    pdf_path = tmp_path / "crop_test.pdf"
    build_synthetic_pdf(pdf_path, ["Page 1"])
    art = ArtifactManager("crop_test", base_dir=tmp_path / "ingest")
    for bad_box in ([1200, 1200, 1500, 1500], [500, 500, 500, 500], [600, 600, 400, 400]):
        bad_clip, bad_dpi = compute_crop_rect_and_dpi(bad_box, fitz.Rect(0, 0, 600, 800), crop_cfg)
        assert not bad_clip.is_empty
        assert bad_clip.width >= 1.0 and bad_clip.height >= 1.0
        with fitz.open(str(pdf_path)) as doc:
            pix = doc[0].get_pixmap(dpi=bad_dpi, clip=bad_clip)
            out_png = tmp_path / f"ok_{bad_box[0]}.png"
            pix.save(str(out_png))
            assert out_png.exists()

    elem_crops = crop_elements(
        pdf_path,
        "Fig_1",
        page_num=1,
        visual_clip_rect=fitz.Rect(0, 0, 200, 200),
        element_boxes=[
            VisualBox(id="bad_oob", found=True, box_2d=[1200, 1200, 1500, 1500]),
            VisualBox(id="bad_zero", found=True, box_2d=[500, 500, 500, 500]),
            VisualBox(id="good_inv", found=True, box_2d=[400, 400, 100, 100]),
        ],
        artifacts=art,
        config=SimpleNamespace(gemini=SimpleNamespace(crop=crop_cfg)),
    )
    assert "bad_oob" not in elem_crops
    assert "bad_zero" not in elem_crops
    assert "good_inv" in elem_crops and elem_crops["good_inv"][0].exists()

    # 4. Unified crop naming in run_crop_visuals ({id}__p{page_num}.png)
    cfg_crop = IngestionConfig(ingestion_dir=tmp_path / "ingest2")
    art2 = ArtifactManager("crop_test", base_dir=cfg_crop.ingestion_dir)
    crops_map = run_crop_visuals(
        pdf_path,
        Manifest(visuals=[ManifestVisual(id="Fig_1", type="chart", pages=[1], description="c")]),
        {1: PageLocalization(page=1, boxes=[VisualBox(id="Fig_1", box_2d=[100, 100, 400, 400])])},
        art2,
        cfg_crop,
    )
    assert crops_map["Fig_1"][0].name == "Fig_1__p1.png"

    # 5. VisualParsingService rejects out-of-range page numbers [0] / [99] cleanly
    ing_dir = tmp_path / "ingest_svc"
    pdf_dir = tmp_path / "pdfs_svc"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    build_synthetic_pdf(pdf_dir / "doc_oob.pdf", ["Only page 1"])
    svc_art = ArtifactManager("doc_oob", base_dir=ing_dir)
    svc_art.save_text(svc_art.document_md_path, '<visual id="V_oob" type="table">\nV\n</visual>')
    svc_art.save_json(
        svc_art.manifest_json_path,
        Manifest(
            visuals=[ManifestVisual(id="V_oob", type="table", pages=[0, 99], description="oob")]
        ),
    )
    svc = VisualParsingService(
        config=IngestionConfig(ingestion_dir=ing_dir),
        pdf_dir=pdf_dir,
        ingestion_dir=ing_dir,
    )
    recs = svc.parse_visuals("doc_oob", ["V_oob"])
    assert recs["V_oob"].status == "failed"


def test_batch5_bug022_unresolved_visual_tag_not_cached_and_fails_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import ExecutionConfig, IngestionConfig
    from ae.core.exceptions import GeminiEmptyResponseError
    from ae.core.storage import DocumentRepository
    from ae.ingestion.parsers.gemini.parser import GeminiParser
    from ae.ingestion.use_case import IngestDocumentsRequest, IngestDocumentsUseCase

    pdf_path = tmp_path / "doc_bad_vis.pdf"
    build_synthetic_pdf(pdf_path, ["Page 1 normal prose.", "Page 2 table content."])
    ing_dir = tmp_path / "ingest"
    cfg = IngestionConfig(
        ingestion_dir=ing_dir,
        execution=ExecutionConfig(
            silent_error_guard=True,
            concurrency={"max_documents": 1, "max_requests_per_document": 1},
        ),
    )
    monkeypatch.setattr(GeminiParser, "_resolve_api_key", staticmethod(lambda: "dummy"))
    parser = GeminiParser(cfg)

    def _gen_text_bad(contents: list[Any], **kwargs: Any) -> str:
        prompt_str = " ".join(str(c) for c in contents if isinstance(c, str))
        if "physical page 1 " in prompt_str:
            return "Page 1 normal prose with full details from the document."
        return 'Broken visual:\n<visual id="Table_2">Table 2 unclosed'

    mock_client = SimpleNamespace(
        make_pdf_part=lambda p: f"part:{Path(p).name}",
        generate_text=_gen_text_bad,
        generate_structured=lambda *_a, **_kw: pytest.fail(
            "Stage 2 must not run on unresolved Stage 1"
        ),
        get_all_stage_usage=lambda **_kw: {},
        get_scope_counters=lambda **_kw: {},
    )
    parser._client = mock_client

    with pytest.raises(GeminiEmptyResponseError):
        parser.parse(pdf_path)

    arts = ArtifactManager("doc_bad_vis", base_dir=ing_dir)
    assert arts.has_parse_text_artifact() is False
    assert arts.has_manifest_artifact() is False
    assert not arts.document_md_path.exists()
    # Valid page 1 chunk was cached; broken page 2 chunk was NOT cached
    assert (arts.chunks_dir / "chunk_1_1.md").exists()
    assert not (arts.chunks_dir / "chunk_2_2.md").exists()

    # Next run via UseCase must NOT skip the failed doc. Strict fail-closed metadata
    # invalidation clears the stale Stage 01 chunk cache before regenerating.
    calls_on_retry: list[str] = []

    def _gen_text_fixed(contents: list[Any], **kwargs: Any) -> str:
        prompt_str = " ".join(str(c) for c in contents if isinstance(c, str))
        calls_on_retry.append(prompt_str)
        return '<visual id="Table_2">Table 2 fixed</visual>'

    parser._client = SimpleNamespace(
        make_pdf_part=lambda p: f"part:{Path(p).name}",
        generate_text=_gen_text_fixed,
        generate_structured=lambda *_a, **_kw: Manifest(
            visuals=[ManifestVisual(id="Table_2", type="table", pages=[2], description="T2")]
        ),
        get_all_stage_usage=lambda **_kw: {},
        get_scope_counters=lambda **_kw: {},
    )
    monkeypatch.setattr("ae.ingestion.use_case.get_parser", lambda *_a, **_kw: parser)
    uc = IngestDocumentsUseCase(document_repo=DocumentRepository(ingestion_dir=ing_dir))
    resp = uc.execute(
        IngestDocumentsRequest(
            input_paths=[pdf_path],
            output_dir=ing_dir,
            parser_config=cfg,
            overwrite=False,
        )
    )
    assert resp.success is True
    assert resp.documents_parsed == 1
    assert len(calls_on_retry) == 2  # Missing stage meta -> strict cache miss re-runs both pages
    assert '<visual id="Table_2" type="table">' in arts.document_md_path.read_text(encoding="utf-8")


def test_batch5_bug023_use_case_overwrite_circuit_breaker_and_all_failed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.core.llm.circuit_breaker import CircuitBreakerError
    from ae.core.storage import DocumentRepository
    from ae.ingestion.use_case import IngestDocumentsRequest, IngestDocumentsUseCase

    pdf1 = tmp_path / "doc1.pdf"
    pdf2 = tmp_path / "doc2.pdf"
    pdf1.write_bytes(b"%PDF-1.4\n")
    pdf2.write_bytes(b"%PDF-1.4\n")
    out_dir = tmp_path / "out"
    repo = DocumentRepository(ingestion_dir=out_dir)

    # 1. request.overwrite=True must propagate to request.parser_config.overwrite
    cfg = IngestionConfig(ingestion_dir=out_dir)
    assert cfg.overwrite is False
    seen_overwrite: list[bool] = []
    monkeypatch.setattr(
        "ae.ingestion.use_case.get_parser",
        lambda _name, p_cfg: SimpleNamespace(
            parse=lambda p: (seen_overwrite.append(p_cfg.overwrite) or f"# {p.stem}")
        ),
    )
    resp1 = IngestDocumentsUseCase(repo).execute(
        IngestDocumentsRequest(
            input_paths=[pdf1],
            output_dir=out_dir,
            parser_config=cfg,
            overwrite=True,
        )
    )
    assert resp1.success is True
    assert cfg.overwrite is True
    assert seen_overwrite == [True]

    # 2. CircuitBreakerError must NOT double-increment failed_documents
    def _raise_cb(_p: Path) -> str:
        raise CircuitBreakerError("breaker open")

    monkeypatch.setattr(
        "ae.ingestion.use_case.get_parser",
        lambda _name, _cfg: SimpleNamespace(parse=_raise_cb),
    )
    resp_cb = IngestDocumentsUseCase(repo).execute(
        IngestDocumentsRequest(
            input_paths=[pdf1], output_dir=out_dir, overwrite=True, concurrency=1
        )
    )
    assert resp_cb.success is False
    assert resp_cb.aborted is True
    assert resp_cb.failed_documents == 1

    # 3. 100% failure with ordinary RuntimeError -> success must be False
    def _raise_runtime(_p: Path) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "ae.ingestion.use_case.get_parser",
        lambda _name, _cfg: SimpleNamespace(parse=_raise_runtime),
    )
    resp_fail = IngestDocumentsUseCase(repo).execute(
        IngestDocumentsRequest(
            input_paths=[pdf1, pdf2], output_dir=out_dir, overwrite=True, concurrency=2
        )
    )
    assert resp_fail.success is False
    assert resp_fail.documents_parsed == 0
    assert resp_fail.failed_documents == 2


# ============================================================================
# Fix Batch 6 (BUG-024, BUG-025, BUG-029)
# ============================================================================


def test_batch6_bug024_multicharge_formulas_and_unparseable_expected_formula() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
        formulas_compatible,
        parse_formula_counts,
        smiles_formula_compatible,
    )

    assert parse_formula_counts("C2H10N2+2") == {"C": 2, "H": 10, "N": 2}
    assert parse_formula_counts("C2H9N2+") == {"C": 2, "H": 9, "N": 2}
    assert parse_formula_counts("Fe+2") == {"Fe": 1}
    assert parse_formula_counts("C3H2O4-2") == {"C": 3, "H": 2, "O": 4}
    assert parse_formula_counts("C30H24N6Ru+2") == {"C": 30, "H": 24, "N": 6, "Ru": 1}
    assert parse_formula_counts("C10H12O2 2+") == {"C": 10, "H": 12, "O": 2}
    assert parse_formula_counts("C10H12O2^2+") == {"C": 10, "H": 12, "O": 2}

    assert smiles_formula_compatible("[NH3+]CC[NH3+]", "C2H10N2 2+") is True
    assert smiles_formula_compatible("CCO", "not_a_formula") is False
    assert formulas_compatible("C2H6O", "not_a_formula") is False
    assert formulas_compatible("C10H10O", "") is True


def test_batch6_bug025_vicor_gating_prose_markdown_thinking_and_dup_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from ae.core.schema.config import VisualDomainProfileConfig
    from ae.ingestion.parsers.gemini.stages import ocsr_oracle, rdkit_validation
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
        VisualRoundTripItem,
        VisualRoundTripResponse,
        validate_and_correct_entities,
    )
    from ae.ingestion.parsers.gemini.stages.render_markdown import _render_entities_table

    crop = tmp_path / "scheme.png"
    Image.new("RGB", (32, 32), color="white").save(crop)

    # 1. enable_ocsr=False & enable_ocsr_oracle=False must gate ViCoR completely
    seen_calls: list[dict[str, Any]] = []
    client_disabled = SimpleNamespace(
        generate_structured=lambda _contents, **kw: seen_calls.append(kw)
        or VisualRoundTripResponse(items=[])
    )
    mol_cfg_off = SimpleNamespace(
        validate_rdkit=True,
        enable_ocsr_oracle=False,
        max_retries=0,
        enable_chembl_checks=False,
        visual_roundtrip_mode="unverified_risky",
        visual_roundtrip_min_chain_carbons=6,
        visual_roundtrip_min_heavy_atoms=35,
    )
    profile_off = VisualDomainProfileConfig(
        name="off",
        enable_rdkit=True,
        enable_ocsr=False,
    )
    ent_off = ChemicalEntity(label="1a", smiles="CCCCCCCCc1ccccc1", smiles_valid=True)
    validate_and_correct_entities(
        [ent_off],
        [crop],
        client_disabled,  # type: ignore[arg-type]
        SimpleNamespace(gemini=SimpleNamespace(molecules=mol_cfg_off)),
        visual_domain_profile=profile_off,
    )
    assert seen_calls == []

    # 2. Prose constraint check in ViCoR + mismatch_flagged + Markdown render + thinking forwarding
    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", OrderedDict())
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: None)

    fake_finding_ok = ocsr_oracle.OracleFinding(
        label="1a",
        provenance_status="unverified_valid",
        passed=True,
        expected_formula="C14H21Cl",
        expected_formulas=["C14H21Cl"],
    )
    monkeypatch.setattr(
        rdkit_validation,
        "_call_verify_oracle",
        lambda ents, **_kw: (
            [fake_finding_ok]
            if len(ents) == 1
            else [
                ocsr_oracle.OracleFinding(
                    label=e.label, provenance_status="unverified_valid", passed=True
                )
                for e in ents
            ]
        ),
    )

    recorded_kwargs: list[dict[str, Any]] = []

    def _vicor_reject_prose(_contents: Any, **kw: Any) -> VisualRoundTripResponse:
        recorded_kwargs.append(kw)
        return VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1a",
                    matches_drawing=False,
                    discrepancy="Replaced substituent",
                    corrected_smiles="CCCCCCCCc1ccccc1",  # drops Cl -> violates C14H21Cl
                )
            ]
        )

    stage_cfg = SimpleNamespace(
        provider="gemini",
        model="gemini-3.8-flash",
        temperature=0.0,
        max_output_tokens=2048,
        media_resolution="high",
        thinking_level="high",
        thinking_budget=1024,
    )
    mol_cfg_on = SimpleNamespace(
        validate_rdkit=True,
        enable_ocsr_oracle=True,
        max_retries=0,
        enable_chembl_checks=False,
        visual_roundtrip_mode="unverified_risky",
        visual_roundtrip_min_chain_carbons=6,
        visual_roundtrip_min_heavy_atoms=35,
    )
    cfg_on = SimpleNamespace(
        gemini=SimpleNamespace(
            molecules=mol_cfg_on,
            get_stage_config=lambda _s, **_kw: stage_cfg,
        )
    )
    ent_prose = ChemicalEntity(label="1a", smiles="CCCCCCCCc1ccc(Cl)cc1", smiles_valid=True)
    updated_prose, _ = validate_and_correct_entities(
        [ent_prose],
        [crop],
        SimpleNamespace(generate_structured=_vicor_reject_prose),  # type: ignore[arg-type]
        cfg_on,
    )
    assert recorded_kwargs[0].get("thinking_level") == "high"
    assert recorded_kwargs[0].get("thinking_budget") == 1024
    assert updated_prose[0].smiles == "CCCCCCCCc1ccc(Cl)cc1"
    assert updated_prose[0].provenance_status == "mismatch_flagged"
    assert "visual_roundtrip_rejected_prose" in (updated_prose[0].oracle_notes or "")
    rendered = "\n".join(_render_entities_table(updated_prose))
    assert "<!-- oracle_notes:" in rendered

    # 3. Unresolved matches_drawing=False (empty corrected_smiles) -> mismatch_flagged + Markdown
    ent_empty = ChemicalEntity(label="2a", smiles="CCCCCCCCc1ccccc1", smiles_valid=True)
    updated_empty, _ = validate_and_correct_entities(
        [ent_empty],
        [crop],
        SimpleNamespace(
            generate_structured=lambda _c, **_k: VisualRoundTripResponse(
                items=[
                    VisualRoundTripItem(
                        label="2a",
                        matches_drawing=False,
                        discrepancy="Chain length mismatch",
                        corrected_smiles="",
                    )
                ]
            )
        ),  # type: ignore[arg-type]
        cfg_on,
    )
    assert updated_empty[0].provenance_status == "mismatch_flagged"
    assert "visual_roundtrip_mismatch" in (updated_empty[0].oracle_notes or "")
    assert "<!-- oracle_notes:" in "\n".join(_render_entities_table(updated_empty))

    # 4. Duplicate labels in same visual do not collide
    ent_dup1 = ChemicalEntity(label="dup", smiles="CCCCCCCC(=O)O", smiles_valid=True)
    ent_dup2 = ChemicalEntity(label="dup", smiles="CCCCCCCCC(=O)O", smiles_valid=True)
    updated_dup, _ = validate_and_correct_entities(
        [ent_dup1, ent_dup2],
        [crop],
        SimpleNamespace(
            generate_structured=lambda _c, **_k: VisualRoundTripResponse(
                items=[
                    VisualRoundTripItem(
                        label="dup",
                        matches_drawing=False,
                        discrepancy="First mismatch",
                        corrected_smiles="",
                    ),
                    VisualRoundTripItem(label="dup", matches_drawing=True),
                ]
            )
        ),  # type: ignore[arg-type]
        cfg_on,
    )
    assert updated_dup[0].provenance_status == "mismatch_flagged"
    assert updated_dup[1].provenance_status == "unverified_valid"


def test_batch6_bug029_optional_agent_and_repair_llm_without_api_subblock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    from pydantic import SecretStr

    from ae.core.config.llm_settings import (
        ApiConfig,
        ConfigurableModelSpec,
        GeminiInstanceConfig,
        StageApiClientConfig,
    )
    from ae.core.config.optimization_settings import (
        ExtractionConfig,
        ExtractionExecutionConfig,
    )
    from ae.extraction.client import ExtractionClient

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # 1. repair_llm with provider="api" and NO api subblock (base is gemini)
    cfg_repair = ExtractionConfig(
        model=ConfigurableModelSpec(
            provider="gemini",
            model="gemini-3.8-flash",
            gemini=GeminiInstanceConfig(api_key=SecretStr("gem-inline-key")),
        ),
        execution=ExtractionExecutionConfig(
            repair_llm=ConfigurableModelSpec(
                provider="api",
                model="openai/gpt-4o-mini",
            ),
            agent_llm=ConfigurableModelSpec(
                provider="gemini",
                model="gemini-3.8-flash",
            ),
        ),
        api_client=StageApiClientConfig(timeout=60, max_retries=1, rate_limit_delay=0.0),
    )
    client1 = ExtractionClient(cfg_repair)
    captured1: list[Any] = []
    with patch(
        "ae.extraction.client.create_chat_model",
        side_effect=lambda cfg, **kw: captured1.append(cfg) or SimpleNamespace(),
    ):
        client1.get_repair_chat_model()
        client1.get_agent_chat_model()

    assert len(captured1) == 2
    assert captured1[0].provider == "api"
    assert captured1[0].api is not None
    assert captured1[0].api.api_key.get_secret_value() == "or-env-key"
    assert captured1[1].provider == "gemini"
    assert captured1[1].gemini is not None
    assert captured1[1].gemini.api_key.get_secret_value() == "gem-inline-key"

    # 2. agent_llm with provider="api" and NO api subblock inherits base api_key & base_url
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg_inherit = ExtractionConfig(
        model=ConfigurableModelSpec(
            provider="api",
            model="deepseek/deepseek-v4.1-flash",
            api=ApiConfig(
                max_tokens=4096,
                api_key=SecretStr("base-api-key"),
                base_url="https://custom.proxy.local/v1",
            ),
        ),
        execution=ExtractionExecutionConfig(
            agent_llm=ConfigurableModelSpec(
                provider="api",
                model="openai/gpt-4o-mini",
            ),
        ),
        api_client=StageApiClientConfig(timeout=60, max_retries=1, rate_limit_delay=0.0),
    )
    client2 = ExtractionClient(cfg_inherit)
    captured2: list[Any] = []
    with patch(
        "ae.extraction.client.create_chat_model",
        side_effect=lambda cfg, **kw: captured2.append(cfg) or SimpleNamespace(),
    ):
        client2.get_agent_chat_model()

    assert len(captured2) == 1
    assert captured2[0].api is not None
    assert captured2[0].api.api_key.get_secret_value() == "base-api-key"
    assert captured2[0].api.base_url == "https://custom.proxy.local/v1"


def test_batch8_bug033_apply_schema_refinements_typed_defaults_and_row_converter() -> None:
    from ae.core.schema.dynamic_models import create_row_converter
    from ae.semantic_optimization.models import FieldConstraintProposal, SchemaRefinementOutput
    from ae.semantic_optimization.steps.schema_refinement import apply_schema_refinements

    base = SchemaConfig(
        name="batch8_defaults",
        fields={
            "temp": FieldSpec(type=float, required=False),
            "count": FieldSpec(type=int, required=False),
            "is_active": FieldSpec(type=bool, required=False),
            "tags": FieldSpec(type=list[str], required=False),
            "bad_num": FieldSpec(type=float, required=False),
            "label": FieldSpec(type=str, required=False),
        },
        compare_fields=["label", "temp", "count", "is_active"],
    )
    profiles = {
        k: {"active_docs_count": 4, "all_observed_values": ["1"], "distinct_count": 1}
        for k in base.fields
    }
    proposal = SchemaRefinementOutput(
        fields=[
            FieldConstraintProposal(field_name="temp", default_value="25.0"),
            FieldConstraintProposal(field_name="count", default_value="3"),
            FieldConstraintProposal(field_name="is_active", default_value="false"),
            FieldConstraintProposal(field_name="tags", default_value="tag1"),
            FieldConstraintProposal(field_name="bad_num", default_value="N/A"),
            FieldConstraintProposal(field_name="label", default_value="unknown"),
        ]
    )

    refined = apply_schema_refinements(
        base,
        proposal,
        profiles,
        min_enum_doc_support=4,
    )

    assert type(refined.fields["temp"].default) is float
    assert refined.fields["temp"].default == 25.0
    assert type(refined.fields["count"].default) is int
    assert refined.fields["count"].default == 3
    assert type(refined.fields["is_active"].default) is bool
    assert refined.fields["is_active"].default is False
    assert refined.fields["tags"].default is None
    assert refined.fields["bad_num"].default is None
    assert refined.fields["label"].default == "unknown"

    record_model, _ = create_all_models(refined)
    converter = create_row_converter(refined, record_model)
    rec = converter(
        pd.Series(
            {
                "temp": None,
                "count": None,
                "is_active": None,
                "tags": None,
                "bad_num": None,
                "label": None,
            }
        )
    )
    assert rec is not None
    assert type(rec.temp) is float and rec.temp == 25.0
    assert type(rec.count) is int and rec.count == 3
    assert type(rec.is_active) is bool and rec.is_active is False
    assert rec.tags is None
    assert rec.bad_num is None
    assert rec.label == "unknown"


def test_batch8_bug036_corrupted_columns_json_recomputed_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.semantic_optimization.models import (
        CandidateAnalysis,
        FieldAnalysis,
        NegativeFieldResult,
        NegativeRowsOutput,
    )
    from ae.semantic_optimization.steps.negative_analysis import run_negative_analysis

    ctx, _ = _setup_semopt_context(tmp_path, num_docs=1, num_columns=4, resume=True)

    # Seed valid positive/negative rows, plus CORRUPTED columns JSON artifacts
    pos_row_path = ctx.artifacts.get_path("positive", "rows", "doc_01.json", iteration=None)
    pos_row_path.parent.mkdir(parents=True, exist_ok=True)
    pos_row_path.write_text(
        PositiveRowsOutput(
            rows=[
                RowAnalysis(
                    row_id="row_1",
                    Row_Instantiation_Trigger_class="Single_Entity",
                    Row_Instantiation_Trigger_description="One row per entity.",
                    Entity_System_Role_class="Target",
                    Entity_System_Role_description="Target entity.",
                    Entity_Filtration_Boundary_class="Exhaustive_Set",
                    Entity_Filtration_Boundary_description="All.",
                )
            ]
        ).model_dump_json(),
        encoding="utf-8",
    )
    pos_col_path = ctx.artifacts.get_path(
        "positive", "columns", "doc_01_row_1.json", iteration=None
    )
    pos_col_path.parent.mkdir(parents=True, exist_ok=True)
    pos_col_path.write_text('{"fields": [', encoding="utf-8")

    neg_row_path = ctx.artifacts.get_path("negative", "rows", "doc_01.json", iteration=None)
    neg_row_path.parent.mkdir(parents=True, exist_ok=True)
    neg_row_path.write_text(NegativeRowsOutput(gap_rows=[]).model_dump_json(), encoding="utf-8")
    neg_col_path = ctx.artifacts.get_path(
        "negative", "columns", "doc_01_row_1.json", iteration=None
    )
    neg_col_path.parent.mkdir(parents=True, exist_ok=True)
    neg_col_path.write_text("{corrupted_json", encoding="utf-8")

    router = make_dspy_predict_router(
        {
            "PositiveColumnAnalysis": lambda **_kw: SimpleNamespace(
                analysis=PositiveColumnsOutput(
                    fields=[
                        FieldAnalysis(
                            row_id="row_1",
                            field_name="record_id",
                            raw_text="Records:",
                            ground_truth="r1",
                            Semantic_Core="Record id",
                            Analytical_Method="Not_Specified",
                            System_Conditions="Not_Specified",
                            Hierarchy_Level_class="Macro_System",
                            Hierarchy_Level_description="Macro",
                            Semantic_Binding_class="Syntax_Direct",
                            Semantic_Binding_description="Direct",
                            Text_Precision_class="Exact_Value",
                            Text_Precision_description="Exact",
                            Value_Multiplicity_class="Single_Instance",
                            Value_Multiplicity_description="Single",
                            Transformation_description="Direct",
                            Suspected_Ingestion_Or_GT_Issue="None",
                        )
                    ]
                )
            ),
            "NegativeColumnAnalysis": lambda **_kw: SimpleNamespace(
                analysis=NegativeColumnsOutput(
                    fields=[
                        NegativeFieldResult(
                            row_id="row_1",
                            field_name="record_id",
                            candidates=[
                                CandidateAnalysis(
                                    row_id="row_1",
                                    raw_text="Records:",
                                    candidate_value="alt_r",
                                    ground_truth="r1",
                                    Semantic_Core="Alt id",
                                    Analytical_Method="Not_Specified",
                                    System_Conditions="Not_Specified",
                                    Hierarchy_Level_class="Macro_System",
                                    Hierarchy_Level_description="Macro",
                                    Semantic_Binding_class="Syntax_Direct",
                                    Semantic_Binding_description="Direct",
                                    Text_Precision_class="Exact_Value",
                                    Text_Precision_description="Exact",
                                    Value_Multiplicity_class="Single_Instance",
                                    Value_Multiplicity_description="Single",
                                )
                            ],
                        )
                    ]
                )
            ),
        }
    )
    monkeypatch.setattr(dspy, "Predict", router)

    run_positive_analysis(ctx)
    assert len(router.calls_by_signature.get("PositiveColumnAnalysis", [])) >= 1
    reloaded_pos = PositiveColumnsOutput.model_validate_json(
        pos_col_path.read_text(encoding="utf-8")
    )
    assert len(reloaded_pos.fields) >= 1

    run_negative_analysis(ctx)
    assert len(router.calls_by_signature.get("NegativeColumnAnalysis", [])) >= 1
    reloaded_neg = NegativeColumnsOutput.model_validate_json(
        neg_col_path.read_text(encoding="utf-8")
    )
    assert len(reloaded_neg.fields) >= 1


def test_batch9_bug037_dry_run_with_preflight_disabled(tmp_path: Path) -> None:
    from ae.core.schema import ExtractionBundle
    from ae.core.schema.dynamic_models import create_row_converter
    from ae.core.schema.loader import create_signature
    from ae.core.storage import (
        AgentRepository,
        DataSplitRepository,
        DocumentRepository,
        GroundTruthRepository,
    )
    from ae.extraction.manager import AgentManager
    from ae.syntactic_optimization.dataset_builder import DatasetBuilder
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    schema_cfg = SchemaConfig(
        name="batch9_dry_run",
        fields={
            "record_id": FieldSpec(type=str, required=True, description="ID"),
            "value": FieldSpec(type=str, required=False, description="Value"),
        },
        compare_fields=["record_id", "value"],
    )
    record_model, output_model = create_all_models(schema_cfg)
    row_converter = create_row_converter(schema_cfg, record_model)
    sig_cls = create_signature(schema_cfg, record_model, output_model, "Extract records.")
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=record_model,
        output_model=output_model,
        row_converter=row_converter,
        signature=sig_cls,
    )

    ing_dir = tmp_path / "ingestion"
    ing_dir.mkdir(parents=True)
    for did in ("doc_01", "doc_02"):
        (ing_dir / f"{did}.md").write_text(
            f"<!-- document_id: {did} -->\nRecord {did} value 10.\n",
            encoding="utf-8",
        )

    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        [
            {"pdf": "doc_01.pdf", "record_id": "R1", "value": "10"},
            {"pdf": "doc_02.pdf", "record_id": "R2", "value": "20"},
        ]
    ).to_csv(gt_path, index=False)

    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"train": ["doc_01"], "val": ["doc_02"]}), encoding="utf-8")

    doc_repo = DocumentRepository(ingestion_dir=ing_dir)
    gt_repo = GroundTruthRepository()
    split_repo = DataSplitRepository()
    ds_builder = DatasetBuilder(document_repo=doc_repo, gt_repo=gt_repo, split_repo=split_repo)
    agent_mgr = AgentManager(agent_repo=AgentRepository(agents_dir=tmp_path / "agents"))

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=ds_builder,
        agent_manager=agent_mgr,
        gt_repo=gt_repo,
        split_repo=split_repo,
        validator=None,
        enable_preflight_check=False,
    )
    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=sig_cls,
        gt_path=gt_path,
        split_path=split_path,
        student_lm=make_fake_lm(),
        num_trials=1,
        seed=42,
        num_candidates=1,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        minibatch=False,
        minibatch_size=1,
        view_data_batch_size=1,
        metric_threshold=1.0,
        init_temperature=1.0,
        max_errors=1,
        dry_run=True,
        enable_semantic_judge=False,
        ingestion_dir=ing_dir,
    )
    resp = use_case.execute(req)
    assert resp.success is True
    assert resp.trial_count == 0
    assert resp.final_metrics == {"train_size": 1, "val_size": 1}

    # Verify lazy DataValidator actually rejects invalid dry-run dataset when validation fails
    from ae.syntactic_optimization.data_validator import DataValidator, ValidationResult

    failing_validator = DataValidator(gt_repo=gt_repo, split_repo=split_repo)
    failing_validator.validate_dataset = lambda _ds, split_name, **_kw: ValidationResult(  # type: ignore[method-assign]
        success=False,
        errors=[f"Synthetic invalid {split_name}"],
    )
    bad_use_case = SyntacticOptimizationUseCase(
        dataset_builder=ds_builder,
        agent_manager=agent_mgr,
        gt_repo=gt_repo,
        split_repo=split_repo,
        validator=None,
        enable_preflight_check=False,
    )
    # Monkeypatch DataValidator constructor inside use_case module for the failure case
    import ae.syntactic_optimization.use_case as uc_mod

    orig_dv = uc_mod.DataValidator
    uc_mod.DataValidator = lambda **_kw: failing_validator  # type: ignore[misc,assignment]
    try:
        bad_resp = bad_use_case.execute(req)
    finally:
        uc_mod.DataValidator = orig_dv  # type: ignore[misc]
    assert bad_resp.success is False
    assert "Dataset dry run validation failed" in (bad_resp.error_message or "")


def test_batch9_bug038_teacher_traces_cache_invalidation_and_failure_serialization(
    tmp_path: Path,
) -> None:
    from ae.extraction.agent import UniversalExtractor
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
    )

    class _Rec(BaseModel):
        compound_id: str = ""
        value: str = ""

    class _Out(BaseModel):
        records: List[_Rec] = Field(default_factory=list)

    _Sig = dspy.make_signature(
        {"document_text": (str, dspy.InputField()), "extracted_data": (_Out, dspy.OutputField())},
        instructions="Base instruction v1.",
    )
    _SigV2 = dspy.make_signature(
        {"document_text": (str, dspy.InputField()), "extracted_data": (_Out, dspy.OutputField())},
        instructions="Base instruction v2 updated by semopt.",
    )

    def _make_example(doc_id: str, text: str, val: str) -> dspy.Example:
        return dspy.Example(
            doc_id=doc_id,
            document_text=f"<!-- document_id: {doc_id} -->\n{text}",
            extracted_data=_Out(records=[_Rec(compound_id="1a", value=val)]),
        ).with_inputs("document_text")

    trainset_v1 = [_make_example("doc_01", "Original text", "8")]
    trainset_v2 = [_make_example("doc_01", "Modified text", "8")]
    valset = [_make_example("val_01", "Val text", "16")]

    schema_v1 = SchemaConfig(
        name="b9_cache",
        fields={
            "compound_id": FieldSpec(type=str, required=True, description="ID"),
            "value": FieldSpec(type=str, required=True, description="Desc v1"),
        },
        compare_fields=["compound_id", "value"],
    )
    schema_v2 = SchemaConfig(
        name="b9_cache",
        fields={
            "compound_id": FieldSpec(type=str, required=True, description="ID"),
            "value": FieldSpec(type=str, required=True, description="Desc v2 updated by CPSE"),
        },
        compare_fields=["compound_id", "value"],
    )
    assert schema_v1.get_schema_hash() == schema_v2.get_schema_hash()

    class _TeacherAgent:
        def __init__(self, model: str, *, fail_docs: Optional[set[str]] = None) -> None:
            self.model = model
            self.provider = "openrouter"
            self.calls: List[str] = []
            self.fail_docs = fail_docs or set()

        def __call__(self, document_text: str) -> dspy.Prediction:
            self.calls.append(document_text)
            for fd in self.fail_docs:
                if fd in document_text:
                    raise RuntimeError(f"Simulated teacher failure on {fd}")
            return dspy.Prediction(
                extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")]),
                used_tools=["parse_visuals"],
            )

    class _StudentAgent(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            return dspy.Prediction(
                extracted_data=_Out(records=[_Rec(compound_id="1a", value="999")]),
            )

    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    metric = SimpleNamespace(matcher=matcher)
    art_dir = tmp_path / "cache_test"

    def _run_distill(
        *,
        teacher: Any,
        schema_cfg: Optional[SchemaConfig],
        sig_cls: Any,
        train: List[dspy.Example],
        local_art_dir: Path,
    ) -> None:
        dist = ErrorDrivenDistiller(
            metric=metric,
            teacher_agent=teacher,
            proposer_fn=lambda *_a: StudentDistillationPatch(),
            config=DistillationConfig(max_iterations=1, cache_teacher_traces=True),
            schema_config=schema_cfg,
            artifacts_dir=local_art_dir,
        )
        dist.distill(student_agent=_StudentAgent(sig_cls), trainset=train, valset=valset)

    # 1. Initial run populates cache
    t1 = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t1, schema_cfg=schema_v1, sig_cls=_Sig, train=trainset_v1, local_art_dir=art_dir
    )
    assert len(t1.calls) == 1
    cache_payload = json.loads((art_dir / "teacher_traces.json").read_text(encoding="utf-8"))
    assert cache_payload.get("cache_key")
    assert isinstance(cache_payload["records_by_doc"]["doc_01"][0], dict)

    # 2. Identical inputs -> cache hit (0 teacher calls)
    t1_repeat = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t1_repeat,
        schema_cfg=schema_v1,
        sig_cls=_Sig,
        train=trainset_v1,
        local_art_dir=art_dir,
    )
    assert len(t1_repeat.calls) == 0

    # 3. Changing base instruction invalidates cache
    t_instr = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t_instr,
        schema_cfg=schema_v1,
        sig_cls=_SigV2,
        train=trainset_v1,
        local_art_dir=art_dir,
    )
    assert len(t_instr.calls) == 1

    # 4. Changing schema field description (same structural hash) invalidates cache
    t_schema = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t_schema,
        schema_cfg=schema_v2,
        sig_cls=_SigV2,
        train=trainset_v1,
        local_art_dir=art_dir,
    )
    assert len(t_schema.calls) == 1

    # 5. Changing trainset document text invalidates cache
    t_train = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t_train,
        schema_cfg=schema_v2,
        sig_cls=_SigV2,
        train=trainset_v2,
        local_art_dir=art_dir,
    )
    assert len(t_train.calls) == 1

    # 6. Changing teacher model invalidates cache
    t_model = _TeacherAgent("teacher-m2")
    _run_distill(
        teacher=t_model,
        schema_cfg=schema_v2,
        sig_cls=_SigV2,
        train=trainset_v2,
        local_art_dir=art_dir,
    )
    assert len(t_model.calls) == 1

    # 7. Teacher failure on a doc with BaseModel student baseline must serialize dicts (never
    # str(BaseModel))
    #    and must NOT poison teacher_traces.json for subsequent runs.
    fail_art_dir = tmp_path / "fail_cache"
    t_fail = _TeacherAgent("teacher-m1", fail_docs={"doc_01"})
    dist_fail = ErrorDrivenDistiller(
        metric=metric,
        teacher_agent=t_fail,
        proposer_fn=lambda *_a: StudentDistillationPatch(),
        config=DistillationConfig(max_iterations=1, cache_teacher_traces=True),
        schema_config=schema_v1,
        artifacts_dir=fail_art_dir,
    )
    recs_by_doc, _ = dist_fail._collect_teacher_traces(
        trainset_v1,
        student_baseline_preds={"doc_01": [_Rec(compound_id="1a", value="999")]},
        student_baseline_tools={"doc_01": []},
    )
    assert isinstance(recs_by_doc["doc_01"][0], dict)
    assert recs_by_doc["doc_01"][0]["compound_id"] == "1a"

    # Cache must NOT have been persisted with the failed fallback trace, so healthy teacher runs
    # next time
    t_healthy = _TeacherAgent("teacher-m1")
    _run_distill(
        teacher=t_healthy,
        schema_cfg=schema_v1,
        sig_cls=_Sig,
        train=trainset_v1,
        local_art_dir=fail_art_dir,
    )
    assert len(t_healthy.calls) == 1


def test_batch9_bug039_contrastive_diff_field_mismatch_and_doc_balance(
    tmp_path: Path,
) -> None:
    from ae.extraction.agent import UniversalExtractor
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
        compute_contrastive_diff,
    )

    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value", "unit"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )

    # 1. Teacher matched 2/3 fields -> status="field_mismatch" (matched_fields=["compound_id",
    # "value"]),
    #    while Student missed the row completely -> status="fn".
    gt_fm = {"doc_fm": [{"compound_id": "1a", "value": "10", "unit": "mg/mL"}]}
    teacher_fm = {"doc_fm": [{"compound_id": "1a", "value": "10", "unit": "ug/mL"}]}
    student_fm = {"doc_fm": []}

    report_fm = compute_contrastive_diff(teacher_fm, student_fm, gt_fm, matcher)
    missed_rows = [g for g in report_fm.row_gaps if g["kind"] == "missed_tp"]
    assert len(missed_rows) == 1
    assert missed_rows[0]["doc_id"] == "doc_fm"
    assert set(missed_rows[0]["matched_fields"]) == {"compound_id", "value"}
    assert "unit" in missed_rows[0]["mismatched_fields"]

    # Ensure ErrorDrivenDistiller does NOT stop with converged_zero_gaps on this trainset
    class _Out3(BaseModel):
        records: List[Dict[str, str]] = Field(default_factory=list)

    _Sig3 = dspy.make_signature(
        {"document_text": (str, dspy.InputField()), "extracted_data": (_Out3, dspy.OutputField())},
        instructions="Extract 3 fields.",
    )

    ex_train = dspy.Example(
        doc_id="doc_fm",
        document_text="<!-- document_id: doc_fm -->\n1a 10 mg/mL",
        extracted_data=SimpleNamespace(
            records=[SimpleNamespace(compound_id="1a", value="10", unit="mg/mL")]
        ),
    ).with_inputs("document_text")
    ex_val = dspy.Example(
        doc_id="doc_val",
        document_text="<!-- document_id: doc_val -->\n2a 20 mg/mL",
        extracted_data=SimpleNamespace(
            records=[SimpleNamespace(compound_id="2a", value="20", unit="mg/mL")]
        ),
    ).with_inputs("document_text")

    proposer_calls = 0

    def _proposer(gaps, _instr, _descs):  # noqa: ANN001
        nonlocal proposer_calls
        proposer_calls += 1
        assert len(gaps.row_gaps) >= 1
        return StudentDistillationPatch()

    student_agent = UniversalExtractor(_Sig3)
    student_agent.forward = lambda document_text: dspy.Prediction(  # type: ignore[method-assign]
        extracted_data=SimpleNamespace(records=[])
    )
    teacher_agent = lambda document_text: dspy.Prediction(  # noqa: E731
        extracted_data=SimpleNamespace(
            records=[SimpleNamespace(compound_id="1a", value="10", unit="ug/mL")]
        )
    )
    dist = ErrorDrivenDistiller(
        metric=SimpleNamespace(matcher=matcher),
        teacher_agent=teacher_agent,
        proposer_fn=_proposer,
        config=DistillationConfig(max_iterations=1, cache_teacher_traces=False),
        artifacts_dir=tmp_path / "fm_dist",
    )
    _, dist_res = dist.distill(student_agent=student_agent, trainset=[ex_train], valset=[ex_val])
    assert proposer_calls == 1
    assert dist_res.iterations[0]["reason"] != "converged_zero_gaps"

    # 2. Extra FP cap: s_fp_count=4, t_fp_count=2 -> at most (4 - 2) = 2 extra_fp rows
    gt_fp = {"doc_fp": [{"compound_id": "1a", "value": "10", "unit": "mg/mL"}]}
    teacher_fp = {
        "doc_fp": [
            {"compound_id": "1a", "value": "10", "unit": "mg/mL"},
            {"compound_id": "fp_t1", "value": "1", "unit": "x"},
            {"compound_id": "fp_t2", "value": "2", "unit": "x"},
        ]
    }
    student_fp = {
        "doc_fp": [
            {"compound_id": "1a", "value": "10", "unit": "mg/mL"},
            {"compound_id": "fp_s1", "value": "11", "unit": "y"},
            {"compound_id": "fp_s2", "value": "12", "unit": "y"},
            {"compound_id": "fp_s3", "value": "13", "unit": "y"},
            {"compound_id": "fp_s4", "value": "14", "unit": "y"},
        ]
    }
    report_fp = compute_contrastive_diff(teacher_fp, student_fp, gt_fp, matcher)
    extra_fps = [g for g in report_fp.row_gaps if g["kind"] == "extra_fp"]
    assert len(extra_fps) == 2

    # 3. Document balance: noisy doc_1 (30 row & field gaps) must NOT starve doc_2 (2 row & field
    # gaps)
    gt_bal = {
        "doc_1": [{"compound_id": f"c_{i}", "value": str(i), "unit": "mg"} for i in range(30)],
        "doc_2": [{"compound_id": f"d_{i}", "value": str(i), "unit": "mg"} for i in range(2)],
    }
    teacher_bal = gt_bal
    # Student gets compound_id right on doc_1/doc_2 for first 15 vs 2 rows (field gaps on
    # value/unit)
    # and misses remaining 15 rows on doc_1 + misses row 1 on doc_2 (Wait: test both row_gaps &
    # field_gaps)
    student_bal = {
        "doc_1": [{"compound_id": f"c_{i}", "value": "BAD", "unit": "BAD"} for i in range(15)],
        "doc_2": [{"compound_id": "d_0", "value": "BAD", "unit": "BAD"}],
    }
    report_bal = compute_contrastive_diff(
        teacher_bal, student_bal, gt_bal, matcher, max_gaps_per_class=10
    )
    assert len(report_bal.row_gaps) == 10
    assert "doc_2" in {g["doc_id"] for g in report_bal.row_gaps}
    assert len(report_bal.field_gaps) == 10
    assert "doc_2" in {g["doc_id"] for g in report_bal.field_gaps}


# ============================================================================
# Fix Batch 10 TDD Tests: BUG-042, BUG-043, BUG-044
# ============================================================================


def test_batch10_bug042_json_safe_pair_results_and_audit_queue_with_subrecord(
    tmp_path: Path,
) -> None:
    (
        "BUG-042: _json_safe_pair_results and save_blind_audit_queue handle nested "
        "BaseModel/SubRecord."
    )
    from ae.core.evaluation.hitl_audit import build_blind_audit_queue, save_blind_audit_queue
    from ae.core.evaluation.runner import _json_safe_pair_results

    class _Sub(BaseModel):
        channel: str
        reading: float

    class _Rec(BaseModel):
        name: str
        sub: _Sub
        subs: List[_Sub]

    class _SubJudge:
        model = "stub-sub-judge"

        def __call__(self, messages: List[Dict[str, str]], **kwargs: Any) -> List[str]:
            return [
                json.dumps(
                    {
                        "sub": {"reasoning": "different channel", "match": "NO"},
                        "subs": {"reasoning": "equivalent list", "match": "YES"},
                    }
                )
            ]

    matcher = RecordMatcher(
        fields_to_compare=["name", "sub", "subs"],
        float_tolerance=0.05,
        student_llm=_SubJudge(),
        enable_semantic_judge=True,
    )
    preds = [
        _Rec(
            name="sample_a",
            sub=_Sub(channel="UV", reading=254.0),
            subs=[_Sub(channel="FL", reading=410.0)],
        )
    ]
    gts = [
        _Rec(
            name="sample_a",
            sub=_Sub(channel="IR", reading=1700.0),
            subs=[_Sub(channel="Fluorescence", reading=410.0)],
        )
    ]

    rep = matcher.get_detailed_report(preds, gts, task_name="sub_test")
    safe_pairs = _json_safe_pair_results(rep["pair_results"])
    dumped = json.dumps(safe_pairs)
    loaded = json.loads(dumped)
    assert loaded[0]["mismatched_fields"]["sub"]["pred"] == {"channel": "UV", "reading": 254.0}
    assert loaded[0]["mismatched_fields"]["sub"]["gold"] == {"channel": "IR", "reading": 1700.0}
    assert loaded[0]["soft_match_details"]["subs"]["pred"] == [{"channel": "FL", "reading": 410.0}]

    raw_report = {
        "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
        "variants": {
            "post_audit": {
                "overall": {"per_field_f1": {"name": 1.0, "sub": 0.0, "subs": 1.0}},
                "per_doc": {
                    "doc_1": {
                        "tp": 2,
                        "fp": 1,
                        "fn": 1,
                        "semantic_f1": 0.6667,
                        "semantic_precision": 0.6667,
                        "semantic_recall": 0.6667,
                        "field_correct": {"name": 1, "sub": 0, "subs": 1},
                        "field_total": {"name": 1, "sub": 1, "subs": 1},
                        "pair_results": rep["pair_results"],
                    }
                },
            }
        },
    }
    queue = build_blind_audit_queue(raw_report, soft_sample_rate=1.0)
    q_path, _ = save_blind_audit_queue(queue, tmp_path / "audit_queue.json")
    saved_items = json.loads(q_path.read_text(encoding="utf-8"))["items"]
    assert len(saved_items) == 2
    sub_item = next(it for it in saved_items if it["field"] == "sub")
    assert sub_item["pred_value"] == {"channel": "UV", "reading": 254.0}
    assert sub_item["gold_value"] == {"channel": "IR", "reading": 1700.0}


def test_batch10_bug043_partial_interactive_audit_preserves_unanswered_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """BUG-043: partial --interactive-audit keeps skipped/unanswered items in audit_queue.json."""
    from ae.core.evaluation import runner as eval_runner
    from ae.core.evaluation.hitl_audit import run_interactive_blind_audit as _real_interactive

    eval_main = eval_runner.main

    report = {
        "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
        "split": "test",
        "doc_ids": ["doc_1"],
        "slices": {},
        "variants": {
            "post_audit": {
                "gt_path": str(tmp_path / "gt.csv"),
                "overall": {
                    "doc_count": 1,
                    "doc_ids": ["doc_1"],
                    "total_gts": 1,
                    "total_preds": 1,
                    "semantic_micro_f1": 0.25,
                    "semantic_macro_f1": 0.25,
                    "strict_micro_f1": 0.25,
                    "strict_macro_f1": 0.25,
                    "per_field_f1": {"f1": 1.0, "f2": 0.0, "f3": 0.0, "f4": 0.0},
                    "strict_per_field_f1": {"f1": 1.0, "f2": 0.0, "f3": 0.0, "f4": 0.0},
                },
                "slices": {},
                "per_doc": {
                    "doc_1": {
                        "semantic_f1": 0.25,
                        "semantic_precision": 0.25,
                        "semantic_recall": 0.25,
                        "strict_f1": 0.25,
                        "strict_precision": 0.25,
                        "strict_recall": 0.25,
                        "gts": 1,
                        "preds": 1,
                        "fields": {"f1": 1.0, "f2": 0.0, "f3": 0.0, "f4": 0.0},
                        "strict_fields": {"f1": 1.0, "f2": 0.0, "f3": 0.0, "f4": 0.0},
                        "field_correct": {"f1": 1, "f2": 0, "f3": 0, "f4": 0},
                        "field_total": {"f1": 1, "f2": 1, "f3": 1, "f4": 1},
                        "tp": 1,
                        "fp": 3,
                        "fn": 3,
                        "pair_results": [
                            {
                                "status": "field_mismatch",
                                "pred_index": 0,
                                "gt_index": 0,
                                "pred": {"f1": "ok", "f2": "p2", "f3": "p3", "f4": "p4"},
                                "gold": {"f1": "ok", "f2": "g2", "f3": "g3", "f4": "g4"},
                                "matched_fields": ["f1"],
                                "strict_matched_fields": ["f1"],
                                "soft_matched_fields": [],
                                "soft_match_details": {},
                                "mismatched_fields": {
                                    "f2": {
                                        "pred": "p2",
                                        "gold": "g2",
                                        "reason": "value_mismatch",
                                        "judge_evaluated": True,
                                    },
                                    "f3": {
                                        "pred": "p3",
                                        "gold": "g3",
                                        "reason": "value_mismatch",
                                        "judge_evaluated": True,
                                    },
                                    "f4": {
                                        "pred": "p4",
                                        "gold": "g4",
                                        "reason": "value_mismatch",
                                        "judge_evaluated": True,
                                    },
                                },
                            }
                        ],
                    }
                },
            }
        },
    }
    eval_json = tmp_path / "eval.json"
    eval_json.write_text(json.dumps(report), encoding="utf-8")

    # 1. Partial audit: answer 1st ('y'), skip 2nd ('s'), quit on 3rd ('q')
    answers_iter = iter(["y", "s", "q"])
    monkeypatch.setattr(
        eval_runner,
        "run_interactive_blind_audit",
        lambda q: _real_interactive(q, input_fn=lambda _prompt="": next(answers_iter)),
    )
    queue_path = tmp_path / "queue.json"
    out_json = tmp_path / "audited.json"
    rc = eval_main(
        [
            "--report-json",
            str(eval_json),
            "--export-audit-queue",
            str(queue_path),
            "--interactive-audit",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    saved_items = json.loads(queue_path.read_text(encoding="utf-8"))["items"]
    assert len(saved_items) == 3
    assert [it.get("verdict") for it in saved_items] == ["YES", None, None]
    audited = json.loads(out_json.read_text(encoding="utf-8"))
    assert audited["audit_summary"]["total_reviewed"] == 1

    # 2. Quit immediately with 0 answers -> no bogus "Audit applied: reviewed=0" banner
    capsys.readouterr()
    monkeypatch.setattr(
        eval_runner,
        "run_interactive_blind_audit",
        lambda q: _real_interactive(q, input_fn=lambda _prompt="": "q"),
    )
    queue2_path = tmp_path / "queue2.json"
    rc2 = eval_main(
        [
            "--report-json",
            str(eval_json),
            "--export-audit-queue",
            str(queue2_path),
            "--interactive-audit",
        ]
    )
    assert rc2 == 0
    out_text = capsys.readouterr().out
    assert "Audit applied: reviewed=0" not in out_text
    assert len(json.loads(queue2_path.read_text(encoding="utf-8"))["items"]) == 3


def test_batch10_bug044_cache_guard_checks_provider_and_semantic_judge(
    tmp_path: Path,
) -> None:
    """BUG-044: frozen cache guard rejects real cached providers and semantic_judge.enable_cache."""
    from unittest.mock import patch

    from pydantic import SecretStr

    from ae.core.config.llm_settings import ApiConfig, ConfigurableModelSpec, LLMInstanceConfig
    from ae.core.llm.provider import DSPyLMAdapter, create_lm

    # Build minimal evaluation workspace
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        render_schema_yaml(
            "cache_guard_t2",
            {
                "fields": {"compound_id": {"type": "str", "description": "ID"}},
                "compare_fields": ["compound_id"],
            },
        ),
        encoding="utf-8",
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": [], "val": [], "test": ["doc_1"]}), encoding="utf-8"
    )
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame([{"pdf": "doc_1.pdf", "compound_id": "A1"}]).to_csv(gt_path, index=False)
    ext_dir = tmp_path / "extracted"
    ext_dir.mkdir()
    (ext_dir / "doc_1.json").write_text(
        json.dumps({"records": [{"compound_id": "A1"}]}), encoding="utf-8"
    )

    # 1a. Real OpenRouterLM with enable_cache=True wrapped in DSPyLMAdapter
    cfg_cached = LLMInstanceConfig(
        provider="api",
        model="openai/gpt-4o-mini",
        timeout=60,
        max_retries=1,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=0.95,
        enable_cache=True,
        api=ApiConfig(api_key=SecretStr("sk-test"), max_tokens=128, openrouter_cache=False),
    )
    adapter_cached = DSPyLMAdapter(create_lm(cfg_cached, enable_circuit_breaker=False))
    with pytest.raises(ValueError, match="enable_cache=False"):
        evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"post_audit": gt_path},
            student_llm=adapter_cached,
            enable_semantic_judge=True,
            require_cache_disabled=True,
        )

    # 1b. Real OpenRouterLM with enable_cache=False but openrouter_cache=True
    cfg_or_cached = LLMInstanceConfig(
        provider="api",
        model="openai/gpt-4o-mini",
        timeout=60,
        max_retries=1,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=0.95,
        enable_cache=False,
        api=ApiConfig(api_key=SecretStr("sk-test"), max_tokens=128, openrouter_cache=True),
    )
    raw_or_lm = create_lm(cfg_or_cached, enable_circuit_breaker=False)
    with pytest.raises(ValueError, match="enable_cache=False"):
        evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"post_audit": gt_path},
            student_llm=DSPyLMAdapter(raw_or_lm),
            enable_semantic_judge=True,
            require_cache_disabled=True,
        )

    # 1c. Raw provider without DSPyLMAdapter
    with pytest.raises(ValueError, match="enable_cache=False"):
        evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"post_audit": gt_path},
            student_llm=raw_or_lm,
            enable_semantic_judge=True,
            require_cache_disabled=True,
        )

    # 2a. Top-level semantic_judge.enable_cache=True with extraction.enable_cache=False
    judge_spec = ConfigurableModelSpec(
        provider="api",
        model="openai/gpt-4o-mini",
        enable_cache=True,
        api=ApiConfig(api_key=SecretStr("sk-test"), max_tokens=128, openrouter_cache=True),
    )
    settings_judge_cached = SimpleNamespace(
        extraction=SimpleNamespace(enable_cache=False),
        semantic_judge=judge_spec,
        get_semantic_judge_llm_config=lambda: judge_spec.to_instance_config(enable_cache=False),
        llm=SimpleNamespace(student=None, semantic_judge=None),
        circuit_breaker=None,
    )
    with pytest.raises(ValueError, match="semantic_judge"):
        evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"post_audit": gt_path},
            enable_semantic_judge=True,
            require_cache_disabled=True,
            settings=settings_judge_cached,  # type: ignore[arg-type]
        )

    # 2b. --allow-cache (require_cache_disabled=False, enable_cache=None) respects
    # semantic_judge.enable_cache=True
    captured: Dict[str, Any] = {}

    class _FakeLM:
        model = "openai/gpt-4o-mini"

        def __call__(self, prompt=None, **kwargs):
            return ["{}"]

    def _fake_create_lm(cfg, **kwargs):
        captured["cfg"] = cfg
        captured["kwargs"] = kwargs
        return _FakeLM()

    with patch("ae.core.llm.provider.create_lm", side_effect=_fake_create_lm):
        rep = evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"post_audit": gt_path},
            enable_semantic_judge=True,
            require_cache_disabled=False,
            enable_cache=None,
            settings=settings_judge_cached,  # type: ignore[arg-type]
        )
    assert captured["cfg"].enable_cache is True
    assert captured["cfg"].api is not None and captured["cfg"].api.openrouter_cache is True
    assert captured["kwargs"]["enable_cache"] is True
    assert rep["provenance"]["enable_cache"] is True


# ============================================================================
# Fix Batch 11 (P2): BUG-046, BUG-054, BUG-060, BUG-071, BUG-090
# ============================================================================


def test_batch11_bug046_atomic_write_helpers_and_sidecar_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from ae.core.utils import (
        atomic_write_json,
        atomic_write_text,
        atomic_write_text_with_sidecar,
    )
    from ae.semantic_optimization.context import ArtifactManager as SemOptArtifactManager

    target_txt = tmp_path / "doc.txt"
    atomic_write_text(target_txt, "initial-ok")
    assert target_txt.read_text(encoding="utf-8") == "initial-ok"

    target_json = tmp_path / "data.json"
    atomic_write_json(target_json, {"ok": 1})
    assert json.loads(target_json.read_text(encoding="utf-8")) == {"ok": 1}

    # Simulated mid-write failure in os.replace preserves previous valid content and cleans .tmp
    real_replace = os.replace

    def _boom_replace(src: Any, dst: Any) -> None:
        if Path(dst) == target_json:
            raise OSError("Simulated disk full during replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="Simulated disk full"):
        atomic_write_json(target_json, {"ok": 2})

    assert json.loads(target_json.read_text(encoding="utf-8")) == {"ok": 1}
    assert list(tmp_path.glob("*.tmp")) == []

    # Sidecar pair: if artifact replace succeeds and sidecar replace fails, stale sidecar must be
    # removed
    art_p = tmp_path / "semopt" / "artifact.json"
    sha_p = art_p.with_suffix(".json.sha256")
    atomic_write_text_with_sidecar(art_p, '{"v": 1}', sha_p, "key_1")
    assert sha_p.read_text(encoding="utf-8") == "key_1"

    def _fail_sidecar_replace(src: Any, dst: Any) -> None:
        if Path(dst) == sha_p:
            raise OSError("Sidecar write failed")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_sidecar_replace)
    with pytest.raises(OSError, match="Sidecar write failed"):
        atomic_write_text_with_sidecar(art_p, '{"v": 2}', sha_p, "key_2")

    assert json.loads(art_p.read_text(encoding="utf-8")) == {"v": 2}
    assert not sha_p.exists()
    assert list(art_p.parent.glob("*.tmp")) == []

    # ArtifactManager.load_or_compute uses atomic_write_text_with_sidecar so resume invalidates
    # cleanly
    monkeypatch.setattr(os, "replace", real_replace)
    mgr = SemOptArtifactManager(tmp_path / "semopt_mgr", resume=True)
    p = mgr.get_path("positive", "rows", "doc_1.json")
    mgr.load_or_compute(p, lambda: {"rows": [1]}, cache_key="k1")

    def _fail_mgr_sidecar(src: Any, dst: Any) -> None:
        if str(dst).endswith(".sha256"):
            raise RuntimeError("Simulated SIGTERM before sidecar")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_mgr_sidecar)
    with pytest.raises(RuntimeError, match="Simulated SIGTERM"):
        mgr.load_or_compute(p, lambda: {"rows": [2]}, cache_key="k2", force_recompute=True)

    monkeypatch.setattr(os, "replace", real_replace)
    recomputed = mgr.load_or_compute(p, lambda: {"rows": [3]}, cache_key="k2")
    assert recomputed == {"rows": [3]}


def test_batch11_bug054_save_agent_collision_and_schema_loader_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt_mod

    import ae.core.storage.agents as agents_mod
    from ae.core.exceptions import RepositoryError
    from ae.core.storage.agents import load_agent, save_agent

    # 1. Two save_agent calls within the same second/microsecond must NOT overwrite each other
    fixed_now = dt_mod.datetime(2026, 12, 14, 10, 20, 30, 123456)

    class _FrozenDatetime(dt_mod.datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "_FrozenDatetime":
            return cls(
                fixed_now.year,
                fixed_now.month,
                fixed_now.day,
                fixed_now.hour,
                fixed_now.minute,
                fixed_now.second,
                fixed_now.microsecond,
            )

    monkeypatch.setattr(agents_mod, "datetime", _FrozenDatetime)
    agents_dir = tmp_path / "agents"
    p1 = save_agent({"step": 1}, agents_dir)
    p2 = save_agent({"step": 2}, agents_dir)
    assert p1 != p2
    assert p1.exists() and p2.exists()
    assert load_agent(p1)[0]["step"] == 1
    assert load_agent(p2)[0]["step"] == 2

    # 2. Non-serializable agent payload must NOT leave an orphan .meta.json or corrupt agent file
    bad_dir = tmp_path / "agents_bad"
    with pytest.raises(RepositoryError):
        save_agent({"bad": object()}, bad_dir, filename="bad_agent.json")
    assert not (bad_dir / "bad_agent.json").exists()
    assert not (bad_dir / "bad_agent.meta.json").exists()

    # 3. load_schema_from_yaml handles fields: null and missing compare_fields with ValueError (not
    # AttributeError/KeyError)
    null_fields_yaml = tmp_path / "null_fields.yaml"
    null_fields_yaml.write_text("name: empty_schema\nfields: null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one field"):
        load_schema_from_yaml(null_fields_yaml)

    no_cmp_yaml = tmp_path / "no_cmp.yaml"
    no_cmp_yaml.write_text(
        "name: no_cmp\nfields:\n  val:\n    type: str\n    description: V\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="compare field"):
        load_schema_from_yaml(no_cmp_yaml)

    # 3b. Omitted float_tolerance uses SchemaConfig default 0.05 (never raw KeyError)
    minimal_yaml = tmp_path / "minimal_schema.yaml"
    minimal_yaml.write_text(
        "name: minimal_schema\n"
        "compare_fields: [val]\n"
        "fields:\n"
        "  val:\n"
        "    type: str\n"
        "    description: V\n",
        encoding="utf-8",
    )
    loaded_minimal = load_schema_from_yaml(minimal_yaml)
    assert loaded_minimal.name == "minimal_schema"
    assert loaded_minimal.compare_fields == ["val"]
    assert loaded_minimal.float_tolerance == 0.05

    # 4. Missing name raises ValueError (never raw KeyError)
    no_name_yaml = tmp_path / "no_name.yaml"
    no_name_yaml.write_text("fields: {}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_schema_from_yaml(no_name_yaml)

    # 5. save_schema_to_yaml round-trip preserves judge_field_descriptions & instruction_file
    rich_schema = SchemaConfig(
        name="rich_roundtrip",
        fields={"val": FieldSpec(type="str", description="Value")},
        compare_fields=["val"],
        float_tolerance=0.02,
        instruction_file="prompts/custom.txt",
        judge_field_descriptions={"val": "Judge hint for val"},
    )
    out_yaml = tmp_path / "rich.yaml"
    save_schema_to_yaml(rich_schema, out_yaml)
    reloaded = load_schema_from_yaml(out_yaml)
    assert reloaded.judge_field_descriptions == {"val": "Judge hint for val"}
    assert reloaded.instruction_file == "prompts/custom.txt"


def test_batch11_bug060_visual_service_client_lock_and_failed_element_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures

    import ae.ingestion.service as svc_mod
    from ae.core.config.optimization_settings import IngestionConfig

    # 1. Lazy client init under concurrent threads constructs GeminiClient once
    init_calls = 0

    class _SlowFakeGeminiClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal init_calls
            time.sleep(0.05)
            init_calls += 1

    monkeypatch.setattr(svc_mod, "GeminiClient", _SlowFakeGeminiClient)
    svc = VisualParsingService(
        config=IngestionConfig(ingestion_dir=tmp_path / "ing_cli"),
        ingestion_dir=tmp_path / "ing_cli",
        pdf_dir=tmp_path / "pdfs",
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        clients = list(ex.map(lambda _: svc.client, range(6)))
    assert init_calls == 1
    assert all(c is clients[0] for c in clients)

    # 2. Failed element parse must NOT overwrite or pollute 04_parse_visuals/elements cache
    ing_dir = tmp_path / "ing_elem"
    pdf_dir = tmp_path / "pdfs_elem"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    build_synthetic_pdf(pdf_dir / "doc_fail_elem.pdf", ["Page 1"])
    art = ArtifactManager("doc_fail_elem", base_dir=ing_dir)
    art.save_text(
        art.document_md_path,
        '<!-- document_id: doc_fail_elem -->\n\n<visual id="F1" type="mixed"/>',
    )
    art.save_json(
        art.manifest_json_path,
        Manifest(visuals=[ManifestVisual(id="F1", type="mixed", pages=[1])]),
    )
    art.save_json(
        art.page_bboxes_path(1),
        PageLocalization(
            page=1, boxes=[VisualBox(id="F1", box_2d=[100, 100, 900, 900], found=True)]
        ),
    )
    art.save_json(
        art.decompositions_dir / "F1.json",
        VisualDecomposition(
            mode="composite",
            elements=[
                ElementManifestItem(
                    element_id="e1",
                    type="molecular_structure",
                    description="Mol e1",
                )
            ],
        ),
    )
    crop_path = art.crops_dir / "F1__p1.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"png")
    elem_cache = art.parsed_elements_dir / "F1__e1.json"
    elem_cache.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(svc_mod, "crop_elements", lambda *a, **k: {"e1": [crop_path]})
    monkeypatch.setattr(
        svc_mod,
        "localize_elements",
        lambda *a, **k: SimpleNamespace(
            boxes=[
                VisualBox(
                    id="e1",
                    element_id="e1",
                    type="molecular_structure",
                    box_2d=[100, 100, 450, 450],
                    found=True,
                )
            ]
        ),
    )
    monkeypatch.setattr(
        svc_mod,
        "parse_single_visual",
        lambda *a, **k: MolecularParseResult(status="failed", entities=[]),
    )
    svc2 = VisualParsingService(
        config=IngestionConfig(ingestion_dir=ing_dir),
        ingestion_dir=ing_dir,
        pdf_dir=pdf_dir,
    )
    import contextlib
    svc2._client = SimpleNamespace(
        get_all_stage_usage=lambda **k: {},
        get_scope_counters=lambda **k: {},
        doc_scope=lambda *a, **k: contextlib.nullcontext(),
    )
    _seed_valid_stage34_metas(
        art,
        svc2.cfg,
        visual_domain_profile=svc2.visual_domain_profile,
        stage4=False,
    )
    recs = svc2.parse_visuals("doc_fail_elem", ["F1"])
    assert recs["F1"].status == "failed"
    assert not elem_cache.exists()


def test_batch11_bug071_tool_node_doc_id_tag_and_weakref_lock_registry(
    tmp_path: Path,
) -> None:
    import gc

    from ae.core.utils import DOC_FILE_LOCKS, get_doc_file_lock

    # 1. Shared WeakValueDictionary lock registry releases unreferenced locks
    temp_paths = [tmp_path / f"doc_{i}.md" for i in range(50)]
    locks = [get_doc_file_lock(p) for p in temp_paths]
    assert get_doc_file_lock(temp_paths[0]) is locks[0]
    del locks
    gc.collect()
    for p in temp_paths:
        assert p.resolve() not in DOC_FILE_LOCKS

    # 2. _tool_node preserves <!-- document_id: doc_id --> when disk {doc_id}.md lacks it
    ing_dir = tmp_path / "ing_tag"
    doc_dir = ing_dir / "doc_tag"
    doc_dir.mkdir(parents=True, exist_ok=True)
    doc_md = doc_dir / "doc_tag.md"
    doc_md.write_text(
        '<!-- document_id: doc_tag -->\n\n<visual id="V1" type="table"/>', encoding="utf-8"
    )

    class _TagOut(BaseModel):
        records: list[dict[str, Any]] = Field(default_factory=list)

    def _fake_parse_visuals(doc_id: str, visual_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        # Simulate VisualParsingService writing {doc_id}.md without the <!-- document_id --> header
        doc_md.write_text(
            '<visual id="V1" type="table">\n| A | B |\n| 1 | 2 |\n</visual>', encoding="utf-8"
        )
        return {"V1": SimpleNamespace(status="success", rendered_markdown="| A | B |\n| 1 | 2 |")}

    fake_vis_svc = SimpleNamespace(parse_visuals=_fake_parse_visuals)
    graph = ExtractionGraph(
        llm=FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "tc_v1", "name": "parse_visuals", "args": {"visual_ids": ["V1"]}}
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "tc_fin", "name": "finalize_evidence", "args": {}}],
                ),
            ],
            structured_responses=[{"records": [{"A": "1", "B": "2"}]}],
        ),
        output_model=_TagOut,
        service=fake_vis_svc,
        ingestion_dir=ing_dir,
        max_tool_iterations=3,
        enable_sanity_checks=False,
    )
    res_state = graph.run(
        '<!-- document_id: doc_tag -->\n\n<visual id="V1" type="table"/>', doc_id="doc_tag"
    )
    assert res_state["document_text"].startswith("<!-- document_id: doc_tag -->")
    assert graph._last_document_texts["doc_tag"].startswith("<!-- document_id: doc_tag -->")


def test_batch11_bug090_error_driven_distiller_respects_cancel_event(
    tmp_path: Path,
) -> None:
    import threading

    from ae.core.schema import ExtractionBundle
    from ae.core.schema.loader import create_signature
    from ae.extraction.agent import UniversalExtractor
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
    )
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    class _CancelRec(BaseModel):
        compound_id: str = Field(default="")
        value: str = Field(default="")

    class _CancelOut(BaseModel):
        records: list[_CancelRec] = Field(default_factory=list)

    schema_cfg = SchemaConfig(
        name="cancel_distill",
        fields={
            "compound_id": FieldSpec(type=str, required=True),
            "value": FieldSpec(type=str, required=True),
        },
        compare_fields=["compound_id", "value"],
    )
    rec_cls, out_cls = create_all_models(schema_cfg)
    cancel_sig = create_signature(schema_cfg, rec_cls, out_cls, instruction="Extract compounds.")
    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )

    class _Metric:
        def __init__(self) -> None:
            self.matcher = matcher

        def __call__(self, ex: Any, pred: Any) -> float:
            return self.matcher.get_detailed_report(
                pred.extracted_data.records, ex.extracted_data.records
            )["f1"]

    trainset = [
        dspy.Example(
            doc_id="tr_1",
            document_text="<!-- document_id: tr_1 -->\n\nC1 = 10.",
            extracted_data=_CancelOut(records=[_CancelRec(compound_id="C1", value="10")]),
        ).with_inputs("document_text"),
        dspy.Example(
            doc_id="tr_2",
            document_text="<!-- document_id: tr_2 -->\n\nC3 = 30.",
            extracted_data=_CancelOut(records=[_CancelRec(compound_id="C3", value="30")]),
        ).with_inputs("document_text"),
    ]
    valset = [
        dspy.Example(
            doc_id="va_1",
            document_text="<!-- document_id: va_1 -->\n\nC2 = 20.",
            extracted_data=_CancelOut(records=[_CancelRec(compound_id="C2", value="20")]),
        ).with_inputs("document_text")
    ]

    cancel_ev = threading.Event()
    proposer_calls = 0

    class _Student(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            instr = self.prog.predict.signature.instructions
            if "tr_1" in document_text:
                val = "10" if "Use Rule 1" in instr else "BAD"
                return dspy.Prediction(
                    extracted_data=_CancelOut(records=[_CancelRec(compound_id="C1", value=val)])
                )
            if "tr_2" in document_text:
                val = "30" if "Use Rule 2" in instr else "BAD"
                return dspy.Prediction(
                    extracted_data=_CancelOut(records=[_CancelRec(compound_id="C3", value=val)])
                )
            val = "20" if "Use Rule 1" in instr else "BAD"
            return dspy.Prediction(
                extracted_data=_CancelOut(records=[_CancelRec(compound_id="C2", value=val)])
            )

    def _proposer(gaps: Any, instr: str, descs: dict[str, str]) -> StudentDistillationPatch:
        nonlocal proposer_calls
        proposer_calls += 1
        if proposer_calls == 1:
            # First iteration succeeds; cancel right after iteration 1 finishes via proposer 2
            return StudentDistillationPatch(global_rules_add=["Use Rule 1."], rationale="r1")
        cancel_ev.set()
        return StudentDistillationPatch(global_rules_add=["Use Rule 2."], rationale="r2")

    art_dir = tmp_path / "distill_cancel"
    distiller = ErrorDrivenDistiller(
        metric=_Metric(),
        teacher_agent=None,
        proposer_fn=_proposer,
        config=DistillationConfig(max_iterations=5, min_improvement=0.05),
        schema_config=schema_cfg,
        artifacts_dir=art_dir,
        cancel_event=cancel_ev,
    )
    best_agent, result = distiller.distill(
        student_agent=_Student(cancel_sig),
        trainset=trainset,
        valset=valset,
    )
    assert result.accepted_iterations == 1
    assert "Use Rule 1." in result.best_instruction
    assert "Use Rule 2." not in result.best_instruction
    assert proposer_calls == 2
    assert (art_dir / "distillation_report.json").exists()

    # Pre-cancelled distiller skips teacher cache write and returns baseline cleanly
    pre_cancel = threading.Event()
    pre_cancel.set()
    pre_dir = tmp_path / "distill_precancel"
    distiller_pre = ErrorDrivenDistiller(
        metric=_Metric(),
        teacher_agent=None,
        proposer_fn=_proposer,
        config=DistillationConfig(max_iterations=3),
        schema_config=schema_cfg,
        artifacts_dir=pre_dir,
        cancel_event=pre_cancel,
    )
    _, pre_res = distiller_pre.distill(
        student_agent=_Student(cancel_sig),
        trainset=trainset,
        valset=valset,
    )
    assert pre_res.accepted_iterations == 0
    assert not (pre_dir / "teacher_traces.json").exists()

    # UseCase forwards request.cancel_event to ErrorDrivenDistiller
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=rec_cls,
        output_model=out_cls,
        signature=cancel_sig,
        row_converter=lambda r: r,
    )
    seen_cancel: list[Any] = []

    class _SpyDistiller:
        def __init__(self, **kwargs: Any) -> None:
            seen_cancel.append(kwargs.get("cancel_event"))

        def distill(self, **kwargs: Any) -> tuple[Any, Any]:
            return kwargs["student_agent"], SimpleNamespace(
                baseline_val_score=0.0, best_val_score=0.0, accepted_iterations=0
            )

    from unittest.mock import patch as _patch

    uc = SyntacticOptimizationUseCase(
        dataset_builder=SimpleNamespace(),
        agent_manager=SimpleNamespace(agent_repo=SimpleNamespace(agents_dir=tmp_path)),
    )
    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=cancel_sig,
        gt_path=tmp_path / "gt.csv",
        split_path=tmp_path / "splits.json",
        student_lm=SimpleNamespace(model="fake", history=[]),
        num_trials=1,
        seed=42,
        num_candidates=1,
        max_bootstrapped_demos=1,
        max_labeled_demos=1,
        minibatch=False,
        minibatch_size=1,
        view_data_batch_size=1,
        metric_threshold=0.0,
        init_temperature=0.5,
        max_errors=1,
        optimizer="distill",
        cancel_event=cancel_ev,
        agents_dir=tmp_path / "agents",
        history_dir=tmp_path / "hist",
    )
    with _patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _SpyDistiller):
        uc._run_distillation(
            base_agent=_Student(cancel_sig),
            trainset=trainset,
            valset=valset,
            metric=_Metric(),
            request=req,
        )
    assert seen_cancel == [cancel_ev]


@pytest.mark.unit
def test_batch12_bug047_pricing_boundaries_and_provider_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-047: pricing prefixes/tags, clamped tokens, SDK objects, reasoning total_tokens=0, "
        "cache_write & default_pricing."
    )
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from pydantic import SecretStr

    from ae.core.config.llm_settings import ApiConfig, GeminiInstanceConfig, LLMInstanceConfig
    from ae.core.llm.pricing import (
        MODEL_PRICING,
        compute_usage_cost,
        extract_usage_tokens,
        is_reasoning_included_in_output,
        lookup_model_pricing,
    )
    from ae.core.llm.provider import GeminiLM, OpenRouterLM

    # 1. Prefixes (gemini/, models/) and OpenRouter :tag suffixes
    assert lookup_model_pricing("gemini/gemini-2.5-pro") == MODEL_PRICING["google/gemini-2.5-pro"]
    assert lookup_model_pricing("models/gemini-2.5-pro") == MODEL_PRICING["google/gemini-2.5-pro"]
    assert (
        lookup_model_pricing("google/gemini-2.5-pro:free") == MODEL_PRICING["google/gemini-2.5-pro"]
    )
    assert (
        lookup_model_pricing("anthropic/claude-sonnet-4.6:nitro")
        == MODEL_PRICING["anthropic/claude-sonnet-4.6"]
    )
    assert lookup_model_pricing("gemini/gemini-3.8-flash") == MODEL_PRICING["gemini-3.8-flash"]

    # 2. Clamping cached_tokens > prompt_tokens / < 0, bool rejection, non-finite provider_cost
    clamped_cost = compute_usage_cost(
        "gemini-3.8-flash",
        {"prompt_tokens": 1000, "cached_tokens": 5000, "completion_tokens": 0},
    )
    assert clamped_cost == pytest.approx(1000 * 0.075 / 1_000_000.0)

    neg_cached_cost = compute_usage_cost(
        "gemini-3.8-flash",
        {"prompt_tokens": 1000, "cached_tokens": -500, "completion_tokens": 0},
    )
    assert neg_cached_cost == pytest.approx(1000 * 0.75 / 1_000_000.0)

    bool_tokens = extract_usage_tokens({"prompt_tokens": True, "cached_tokens": -10})
    assert bool_tokens["prompt_tokens"] == 0
    assert bool_tokens["cached_tokens"] == 0

    inf_cost = compute_usage_cost(
        "gemini-3.8-flash",
        {"prompt_tokens": 1000, "completion_tokens": 0, "provider_cost": float("inf")},
    )
    assert inf_cost == pytest.approx(1000 * 0.75 / 1_000_000.0)

    # 3. SDK attribute objects for prompt_tokens_details / completion_tokens_details
    sdk_usage = SimpleNamespace(
        prompt_tokens=200,
        completion_tokens=100,
        total_tokens=300,
        prompt_tokens_details=SimpleNamespace(cached_tokens=50),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
    )
    parsed_sdk = extract_usage_tokens(sdk_usage)
    assert parsed_sdk["cached_tokens"] == 50
    assert parsed_sdk["reasoning_tokens"] == 40

    # 4. LangChain google_genai with total_tokens=0 and output_token_details must NOT double-bill
    assert (
        is_reasoning_included_in_output(
            "google_genai",
            {
                "input_tokens": 100,
                "output_tokens": 826,
                "total_tokens": 0,
                "output_token_details": {"reasoning": 777},
            },
        )
        is True
    )
    # Gemini SDK with thoughts_token_count and total_token_count=0 must bill thoughts separately
    assert (
        is_reasoning_included_in_output(
            "google_genai",
            {
                "prompt_token_count": 100,
                "candidates_token_count": 49,
                "thoughts_token_count": 777,
                "total_token_count": 0,
            },
        )
        is False
    )

    # GeminiLM fallback total_tokens includes reasoning_tokens when total_token_count is missing
    gem_cfg = LLMInstanceConfig(
        provider="gemini",
        model="gemini-3.8-flash",
        gemini=GeminiInstanceConfig(api_key=SecretStr("test-key")),
        max_retries=1,
        temperature=0.0,
        top_p=1.0,
        enable_cache=False,
    )
    gem_usage = SimpleNamespace(
        prompt_token_count=100,
        candidates_token_count=50,
        thoughts_token_count=200,
        cached_content_token_count=0,
        total_token_count=None,
    )
    fake_gem_client = MagicMock()
    fake_gem_client.models.generate_content.return_value = SimpleNamespace(
        text="ok", usage_metadata=gem_usage
    )
    with patch("google.genai.Client", return_value=fake_gem_client):
        gem_lm = GeminiLM(gem_cfg, circuit_breaker=None)
        gem_lm("ping")
    assert gem_lm.history[-1]["usage"]["total_tokens"] == 350
    assert is_reasoning_included_in_output("Gemini", gem_lm.history[-1]["usage"]) is False

    # 5. cache_write pricing and OpenRouterLM $0.0 default parity
    cw_cost = compute_usage_cost(
        "anthropic/claude-sonnet-4.6",
        {
            "prompt_tokens": 1000,
            "completion_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 300},
        },
    )
    expected_cw = (500 * 3.0 + 200 * 0.3 + 300 * 3.75) / 1_000_000.0
    assert cw_cost == pytest.approx(expected_cw)

    or_cfg = LLMInstanceConfig(
        provider="api",
        model="totally/unknown-openrouter-model",
        timeout=30,
        max_retries=1,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=1.0,
        enable_cache=False,
        api=ApiConfig(max_tokens=128, api_key=SecretStr("sk-test")),
    )
    fake_resp = MagicMock()
    fake_resp.__enter__ = MagicMock(return_value=fake_resp)
    fake_resp.__exit__ = MagicMock(return_value=False)
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
    }
    with patch("ae.core.llm.provider.requests.post", return_value=fake_resp):
        or_lm = OpenRouterLM(or_cfg, circuit_breaker=None)
        or_lm("hi")
    assert or_lm.cumulative_cost == 0.0


@pytest.mark.unit
def test_batch12_bug049_openrouter_retry_preserves_cache_header() -> None:
    """BUG-049: OpenRouterLM._make_request must not pop _openrouter_cache across retries."""
    from unittest.mock import patch

    import requests as req_lib
    from pydantic import SecretStr

    from ae.core.config.llm_settings import ApiConfig, LLMInstanceConfig
    from ae.core.llm.provider import OpenRouterLM

    cfg = LLMInstanceConfig(
        provider="api",
        model="google/gemini-2.5-flash",
        timeout=30,
        max_retries=2,
        temperature=0.0,
        rate_limit_delay=0.0,
        top_p=1.0,
        enable_cache=False,
        api=ApiConfig(max_tokens=128, api_key=SecretStr("sk-test"), openrouter_cache=True),
    )
    lm = OpenRouterLM(cfg, circuit_breaker=None)

    seen_calls: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = ""

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise req_lib.HTTPError(f"HTTP {self.status_code}", response=self)

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_post(
        url: str, json: dict[str, Any], headers: dict[str, str], timeout: Any
    ) -> _FakeResp:
        seen_calls.append({"headers": dict(headers), "json": dict(json)})
        if len(seen_calls) == 1:
            return _FakeResp(503, {})
        return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

    with patch("ae.core.llm.provider.requests.post", side_effect=_fake_post), patch(
        "ae.core.llm.provider.time.sleep"
    ):
        res = lm("hello")

    assert res == ["ok"]
    assert len(seen_calls) == 2
    assert seen_calls[0]["headers"].get("X-OpenRouter-Cache") == "true"
    assert seen_calls[1]["headers"].get("X-OpenRouter-Cache") == "true"
    assert "_openrouter_cache" not in seen_calls[0]["json"]
    assert "_openrouter_cache" not in seen_calls[1]["json"]


@pytest.mark.unit
def test_batch12_bug053_config_paths_isolation_migration_and_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-053: core.yaml paths, _resolve_paths scope, apply_dataset non-config dir, "
        "ExtractionConfig migration, semantic_judge Union."
    )
    import yaml

    from ae.core.config.loader import _resolve_paths
    from ae.core.config.optimization_settings import ExtractionConfig
    from ae.core.config.settings import Settings

    # 1. Settings.load from external CWD resolves generated_schema_file, chart_prompt_file,
    # config_dir to absolute project paths
    ext_cwd = tmp_path / "elsewhere"
    ext_cwd.mkdir()
    monkeypatch.chdir(ext_cwd)
    s_default = Settings.load(load_env_file=False)
    assert s_default.paths.generated_schema_file.is_absolute()
    assert s_default.paths.chart_prompt_file.is_absolute()
    assert s_default.paths.config_dir.is_absolute()

    # 2. _resolve_paths must not corrupt non-path strings with '/' (units, unknown model prefixes,
    # profiles)
    resolved = _resolve_paths(
        {
            "paths": {
                "pdf_dir": "data/raw/pdf",
                "config_dir": "config",
                "dataset": "ds1",
            },
            "semantic_optimization": {
                "execution": {
                    "artifacts_dir": "data/interim/semopt",
                    "corrected_gt_file": "data/interim/semopt/gt.csv",
                },
                "model": {"model": "x-ai/grok-4"},
            },
            "ingestion": {
                "visual_domain_profile": "mg/mL_custom/v1",
                "custom_unit": "mg/mL",
            },
        },
        tmp_path,
    )
    assert resolved["paths"]["pdf_dir"] == str(tmp_path / "data/raw/pdf")
    assert resolved["paths"]["config_dir"] == str(tmp_path / "config")
    assert resolved["paths"]["dataset"] == "ds1"
    assert resolved["semantic_optimization"]["execution"]["artifacts_dir"] == str(
        tmp_path / "data/interim/semopt"
    )
    assert resolved["semantic_optimization"]["execution"]["corrected_gt_file"] == str(
        tmp_path / "data/interim/semopt/gt.csv"
    )
    assert resolved["semantic_optimization"]["model"]["model"] == "x-ai/grok-4"
    assert resolved["ingestion"]["visual_domain_profile"] == "mg/mL_custom/v1"
    assert resolved["ingestion"]["custom_unit"] == "mg/mL"

    # 3. Settings.load(config_path="/tmp/my_cfg", dataset="ds1") anchors to project root, not CWD
    repo_root = Path(__file__).resolve().parents[3]
    my_cfg = tmp_path / "my_cfg"
    my_cfg.mkdir()
    for fname in (
        "core.yaml",
        "ingestion.yaml",
        "extraction.yaml",
        "syntactic_optimization.yaml",
        "semantic_optimization.yaml",
    ):
        (my_cfg / fname).write_text((repo_root / "config" / fname).read_text(encoding="utf-8"))
    s_ds = Settings.load(config_path=my_cfg, load_env_file=False, dataset="ds1")
    assert s_ds.paths.ingestion_dir.is_absolute()
    assert s_ds.paths.ingestion_dir == repo_root / "data" / "interim" / "ds1" / "ingestion"

    # 4. ExtractionConfig legacy migration preserves all ExtractionExecutionConfig v2 fields
    migrated = ExtractionConfig.model_validate(
        {
            "enable_cache": True,
            "enable_source_tracking": True,
            "source_tracking_policy": "repair",
            "manifest_first_batching": True,
            "manifest_batch_size": 4,
            "agent_thinking_level": "high",
        }
    )
    assert migrated.enable_cache is True
    assert migrated.enable_source_tracking is True
    assert migrated.source_tracking_policy == "repair"
    assert migrated.manifest_first_batching is True
    assert migrated.manifest_batch_size == 4
    assert migrated.agent_thinking_level == "high"

    # 5. Settings.semantic_judge with provider="gemini" without timeout/rate_limit_delay applies
    # StageApiClientConfig defaults
    core_data = yaml.safe_load((my_cfg / "core.yaml").read_text(encoding="utf-8"))
    core_data["semantic_judge"] = {
        "provider": "gemini",
        "model": "gemini-3.8-flash",
    }
    (my_cfg / "core.yaml").write_text(yaml.safe_dump(core_data), encoding="utf-8")
    s_judge = Settings.load(config_path=my_cfg, load_env_file=False)
    resolved_judge = s_judge.get_semantic_judge_llm_config()
    assert resolved_judge is not None
    assert resolved_judge.timeout == 120
    assert resolved_judge.rate_limit_delay == pytest.approx(1.0)


@pytest.mark.unit
def test_batch12_bug055_scalar_converter_rejects_truncation_and_non_finite() -> None:
    """BUG-055: _convert_scalar_value rejects fractional floats for int and NaN/inf for float."""
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.core.schema.dynamic_models import (
        _convert_scalar_value,
        create_record_model,
        create_row_converter,
    )

    assert _convert_scalar_value(3.0, int, FieldSpec(type="int")) == 3
    with pytest.raises(ValueError):
        _convert_scalar_value(3.7, int, FieldSpec(type="int"))
    with pytest.raises(ValueError):
        _convert_scalar_value(float("nan"), int, FieldSpec(type="int"))
    for bad_float in ("nan", "inf", "-inf", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _convert_scalar_value(bad_float, float, FieldSpec(type="float"))

    schema = SchemaConfig(
        name="conv_test",
        fields={
            "cid": FieldSpec(type=str, required=True),
            "count": FieldSpec(type=int, required=False),
            "score": FieldSpec(type=float, required=False),
        },
        compare_fields=["cid"],
    )
    record_model = create_record_model(schema)
    conv = create_row_converter(schema, record_model)
    rec = conv({"cid": "A1", "count": 3.7, "score": "nan"})
    assert rec.count is None
    assert rec.score is None


# ============================================================================
# Fix Batch 13 (BUG-056, BUG-057, BUG-058, BUG-059, BUG-063)
# ============================================================================


@pytest.mark.unit
def test_batch13_bug056_stage_meta_vicor_subdir_touched_and_usecase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-056: ViCoR fields & parse_visuals_subdir in Stage 04 fingerprint, touched flags, and "
        "use_case meta check."
    )
    from ae.core.config.optimization_settings import (
        GeminiDefaultsConfig,
        GeminiParserConfig,
        IngestionConfig,
    )
    from ae.core.storage import DocumentRepository
    from ae.ingestion.parsers.gemini.parser import GeminiParser
    from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
    from ae.ingestion.use_case import IngestDocumentsRequest, IngestDocumentsUseCase

    # 1. ViCoR fields + explicit parse_visuals_subdir must change Stage 04 fingerprint
    cfg_base = IngestionConfig(
        ingestion_dir=tmp_path / "ing",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                visual_roundtrip_mode="unverified_risky",
                visual_roundtrip_min_chain_carbons=6,
                visual_roundtrip_min_heavy_atoms=35,
            ),
        ),
    )
    cfg_off = IngestionConfig(
        ingestion_dir=tmp_path / "ing",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                visual_roundtrip_mode="off",
                visual_roundtrip_min_chain_carbons=6,
                visual_roundtrip_min_heavy_atoms=35,
            ),
        ),
    )
    cfg_thresh = IngestionConfig(
        ingestion_dir=tmp_path / "ing",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                visual_roundtrip_mode="unverified_risky",
                visual_roundtrip_min_chain_carbons=4,
                visual_roundtrip_min_heavy_atoms=35,
            ),
        ),
    )
    fp_base = build_stage_fingerprint("parse_visuals", cfg_base)
    fp_off = build_stage_fingerprint("parse_visuals", cfg_off)
    fp_thresh = build_stage_fingerprint("parse_visuals", cfg_thresh)
    fp_subdir = build_stage_fingerprint(
        "parse_visuals", cfg_base, parse_visuals_subdir="04_custom_subdir"
    )
    assert fp_base != fp_off
    assert fp_base != fp_thresh
    assert fp_base != fp_subdir

    # 2. Valid Stage 03 meta + missing Stage 04 meta: failed Stage 04 must NOT stamp
    # .stage_meta.json, and Stage 03 artifacts stay cached.
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf_path = pdf_dir / "doc_meta.pdf"
    build_synthetic_pdf(pdf_path, ["Page 1"])
    ing_dir = tmp_path / "ing_svc"
    am = ArtifactManager("doc_meta", base_dir=ing_dir)
    am.save_json(
        am.manifest_json_path,
        Manifest(visuals=[ManifestVisual(id="Table_1", type="table", pages=[1], description="T1")]),
    )
    am.save_json(
        am.placeholders_json_path,
        [
            {
                "id": "Table_1",
                "caption": "Table 1",
                "page": 1,
                "original_tag": '<visual id="Table_1"/>',
            }
        ],
    )
    am.save_text(am.document_md_path, '<visual id="Table_1" type="table">\nTable 1\n</visual>')
    am.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Table_1", box_2d=[0, 0, 500, 500], found=True)]
        ),
    )
    am.crops_dir.mkdir(parents=True, exist_ok=True)
    (am.crops_dir / "Table_1__p1.png").write_bytes(b"png")
    am.decompositions_dir.mkdir(parents=True, exist_ok=True)
    am.save_json(
        am.decompositions_dir / "Table_1.json",
        VisualDecomposition(mode="single", single_type="table", elements=[]),
    )

    from ae.ingestion.parsers.gemini.schemas import TableParseResult

    monkeypatch.setattr(
        "ae.ingestion.service.parse_single_visual",
        lambda *_a, **_kw: TableParseResult(status="failed", content=""),
    )
    svc = VisualParsingService(config=cfg_base, pdf_dir=pdf_dir, ingestion_dir=ing_dir)
    svc._client = SimpleNamespace(
        doc_scope=lambda _d: __import__("contextlib").nullcontext(),
        get_all_stage_usage=lambda **_kw: {},
        get_scope_counters=lambda **_kw: {},
    )
    _seed_valid_stage34_metas(am, cfg_base, stage4=False)
    res = svc.parse_visuals("doc_meta", ["Table_1"])
    assert res["Table_1"].status == "failed"
    assert am.stage_meta_path("segment_and_crop_visuals_elements").exists()
    assert not am.stage_meta_path("parse_visuals").exists()

    # 3. IngestDocumentsUseCase does not skip existing doc.md if Stage 01/02 .stage_meta.json is
    # stale
    uc_ing = tmp_path / "uc_ing"
    uc_am = ArtifactManager("doc_meta", base_dir=uc_ing)
    uc_am.save_text(uc_am.document_md_path, "<!-- stale -->")
    old_cfg = IngestionConfig(
        ingestion_dir=uc_ing,
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-2.5-flash")),
    )
    new_cfg = IngestionConfig(
        ingestion_dir=uc_ing,
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-2.5-pro")),
    )
    uc_am.write_stage_meta("parse_text", build_stage_fingerprint("parse_text", old_cfg))
    uc_am.write_stage_meta("manifest_visuals", build_stage_fingerprint("manifest_visuals", old_cfg))

    parsed_calls: list[str] = []
    monkeypatch.setattr(GeminiParser, "_resolve_api_key", staticmethod(lambda: "dummy"))
    fake_parser = SimpleNamespace(
        cfg=new_cfg,
        visual_domain_profile=None,
        parse=lambda p: (parsed_calls.append(p.name) or "<!-- fresh -->"),
    )
    monkeypatch.setattr("ae.ingestion.use_case.get_parser", lambda *_a, **_kw: fake_parser)
    resp = IngestDocumentsUseCase(DocumentRepository(ingestion_dir=uc_ing)).execute(
        IngestDocumentsRequest(
            input_paths=[pdf_path],
            output_dir=uc_ing,
            parser_name="gemini",
            parser_config=new_cfg,
            overwrite=False,
        )
    )
    assert resp.documents_parsed == 1
    assert resp.documents_skipped == 0
    assert parsed_calls == ["doc_meta.pdf"]


@pytest.mark.unit
def test_batch13_bug057_callout_priority_tokens_budget_and_dedup() -> None:
    (
        "BUG-057: priority_tokens with short ID enter callouts, max_callout_chars=0 / long paras "
        "enforced, duplicates removed."
    )
    from ae.ingestion.parsers.gemini.stages.context import extract_local_text_context

    dup_para = (
        "Compound 3 showed potent inhibition with HRMS calcd for C18H20N2O2: 296.1525, "
        "and phenyl ring substitution improved solubility."
    )
    long_para = (
        "Compound 12a bearing a fluorophenyl substituent was isolated in 82% yield; "
        "HRMS calcd for C21H19FN4O2: 378.1492. " + ("Analytical NMR details follow. " * 250)
    )
    doc_md = (
        "<!-- document_id: doc_ctx -->\n\n"
        f"{dup_para}\n\n"
        f"{dup_para}\n\n"
        f"{long_para}\n\n"
        "<!-- page_break -->\n\n"
        '<visual id="Figure_1" type="chart">\n'
        "Figure 1. General biological activity overview.\n"
        "</visual>\n\n"
        "Summary paragraph."
    )

    # 1. priority_tokens with single-digit '3' when caption has NO compound tokens
    ctx = extract_local_text_context(
        doc_md,
        "Figure_1",
        caption_map={"Figure_1": "Figure 1. General biological activity overview."},
        priority_tokens=["3", "12a"],
        max_callout_chars=1200,
    )
    assert "In-text callouts:" in ctx
    assert "Compound 3" in ctx
    assert ctx.count("Compound 3 showed potent inhibition") == 1
    # Budget for callout section must not be blown up by 7000-char long_para
    callout_body = ctx.split("In-text callouts:\n", 1)[1]
    assert len(callout_body) <= 1200

    # 2. max_callout_chars=0 and max_ref_chars=0 must suppress callouts and cross-refs
    ctx_zero = extract_local_text_context(
        doc_md,
        "Figure_1",
        caption_map={"Figure_1": "Figure 1. General biological activity overview."},
        priority_tokens=["3"],
        max_callout_chars=0,
        max_ref_chars=0,
    )
    assert "In-text callouts:" not in ctx_zero
    assert "Cross-referenced paragraphs:" not in ctx_zero

    # 3. Single oversized paragraph exceeding max_callout_chars is truncated within budget
    doc_single_long = (
        "<!-- document_id: doc_long -->\n\n"
        f"{long_para}\n\n"
        "<!-- page_break -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Scheme 1. Preparation of 12a.\n"
        "</visual>"
    )
    ctx_trunc = extract_local_text_context(
        doc_single_long,
        "Scheme_1",
        caption_map={"Scheme_1": "Scheme 1. Preparation of 12a."},
        max_callout_chars=400,
    )
    assert "In-text callouts:" in ctx_trunc
    assert len(ctx_trunc.split("In-text callouts:\n", 1)[1]) <= 400


@pytest.mark.unit
def test_batch13_bug058_validate_entities_exception_and_run_parse_visuals_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-058: validate_and_correct_entities failure doesn't crash batch, microscopy/mixed fail "
        "stubs & retry work."
    )
    from ae.core.config.optimization_settings import (
        GeminiDefaultsConfig,
        GeminiParserConfig,
        IngestionConfig,
    )
    from ae.ingestion.parsers.gemini.schemas import (
        ChartParseResult,
        PipelineSummary,
        TableParseResult,
    )
    from ae.ingestion.parsers.gemini.stages.parse_visuals import (
        parse_single_visual,
        run_parse_visuals,
    )

    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ing",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )

    # 1. parse_single_visual returns ChartParseResult(status="failed") on microscopy/mixed exception
    boom_client = SimpleNamespace(
        generate_structured=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("api down"))
    )
    crop = tmp_path / "c.png"
    crop.write_bytes(b"png")
    res_micro = parse_single_visual(
        boom_client,
        ManifestVisual(id="Fig_M", type="microscopy", description="TEM"),
        [crop],
        "TEM",
        cfg,
    )
    assert isinstance(res_micro, ChartParseResult)
    assert res_micro.status == "failed"

    # 2. validate_and_correct_entities raising an unexpected error in service batch does not abort
    # Table_1
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    build_synthetic_pdf(pdf_dir / "batch_doc.pdf", ["Page 1"])
    am = ArtifactManager("batch_doc", base_dir=cfg.ingestion_dir)
    am.save_json(
        am.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(
                    id="Scheme_1", type="molecular_structure", pages=[1], description="S1"
                ),
                ManifestVisual(id="Table_1", type="table", pages=[1], description="T1"),
            ]
        ),
    )
    am.save_text(
        am.document_md_path,
        '<visual id="Scheme_1" type="molecular_structure">\nS1\n</visual>\n\n'
        '<visual id="Table_1" type="table">\nT1\n</visual>',
    )
    am.save_json(
        am.summary_json_path, PipelineSummary(total_placeholders=2, total_manifest_visuals=2)
    )
    am.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="Scheme_1", box_2d=[0, 0, 400, 400], found=True),
                VisualBox(id="Table_1", box_2d=[400, 0, 800, 400], found=True),
            ],
        ),
    )
    am.crops_dir.mkdir(parents=True, exist_ok=True)
    (am.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    (am.crops_dir / "Table_1__p1.png").write_bytes(b"png")
    am.decompositions_dir.mkdir(parents=True, exist_ok=True)
    am.save_json(
        am.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    am.save_json(
        am.decompositions_dir / "Table_1.json",
        VisualDecomposition(mode="single", single_type="table"),
    )

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.rdkit_validation.validate_and_correct_entities",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("oracle unexpected crash")),
    )

    def _gen_struct(_contents, response_schema=None, **_kw):
        if response_schema is MolecularParseResult:
            return MolecularParseResult(entities=[ChemicalEntity(label="1a", smiles="CCO")])
        return TableParseResult(status="success", content="| A |\n|---|\n| 1 |")

    svc = VisualParsingService(config=cfg, pdf_dir=pdf_dir, ingestion_dir=cfg.ingestion_dir)
    svc._client = SimpleNamespace(
        doc_scope=lambda _d: __import__("contextlib").nullcontext(),
        generate_structured=_gen_struct,
        get_all_stage_usage=lambda **_kw: {},
        get_scope_counters=lambda **_kw: {},
    )
    _seed_valid_stage34_metas(am, cfg, stage4=False)
    records = svc.parse_visuals("batch_doc", ["Scheme_1", "Table_1"])
    assert records["Scheme_1"].status == "success"
    assert records["Table_1"].status == "success"
    assert "| A |" in am.document_md_path.read_text(encoding="utf-8")

    # 3. run_parse_visuals skips cached status=="failed" and retries status=="failed"
    am2 = ArtifactManager("retry_doc", base_dir=cfg.ingestion_dir)
    am2.save_json(
        am2.parsed_visuals_dir / "Table_1.json",
        TableParseResult(status="failed", content=""),
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.parse_visuals.time.sleep", lambda _s: None
    )
    calls = {"n": 0}

    def _flaky_gen(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return TableParseResult(status="success", content="| X |\n|---|\n| 9 |")

    res2 = run_parse_visuals(
        SimpleNamespace(generate_structured=_flaky_gen),
        Manifest(visuals=[ManifestVisual(id="Table_1", type="table", pages=[1], description="T")]),
        {"Table_1": [crop]},
        am2,
        cfg,
    )
    assert calls["n"] == 2
    assert res2["Table_1"].status == "success"


@pytest.mark.unit
def test_batch13_bug059_silent_error_guard_mixed_omitted_0x0_and_merged_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-059: mixed results+graphics+DOI omitted, microscopy/mixed parse guard, 0x0 page, "
        "merged_from collision."
    )
    import pymupdf as fitz

    from ae.ingestion.parsers.gemini.schemas import (
        ChartParseResult,
        PlaceholderItem,
        TableParseResult,
    )
    from ae.ingestion.parsers.gemini.stages.manifest_visuals import (
        reconcile_manifest,
        run_render_pages_with_visuals,
    )
    from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
        detect_parse_text_silent_error,
        detect_visual_parse_silent_error,
    )

    # 1. Results continuation + >=5 DOI hits + has_visual_content=True with <!-- omitted --> must
    # trigger silent_omission
    mixed_page_txt = "\n".join(
        [
            "The inhibitory potency of compound 4a increased threefold upon fluorination at C6.",
            "Selective cytotoxicity was maintained across HepG2 and Vero cell lines.",
            "Kinetic assays confirmed reversible competitive binding with Ki = 12 nM.",
            "Time-course experiments showed sustained target engagement over 24 hours.",
            "Metabolic stability in mouse liver microsomes exceeded 60 minutes.",
            "Plasma protein binding remained below 85% for all tested analogues.",
            "Oral bioavailability in rats reached 42% at a 10 mg/kg dose.",
            "No significant hERG channel inhibition was observed up to 30 uM.",
            "Crystallographic soaking revealed a conserved hydrogen bond to Asp112.",
            "These findings establish a robust SAR trend for the benzimidazole series.",
            "References",
            "[1] A. Author doi:10.1000/1",
            "[2] B. Author doi:10.1000/2",
            "[3] C. Author doi:10.1000/3",
            "[4] D. Author doi:10.1000/4",
            "[5] E. Author doi:10.1000/5",
        ]
    )
    err = detect_parse_text_silent_error(
        "<!-- omitted -->",
        pdf_page_text=mixed_page_txt,
        has_visual_content=True,
    )
    assert err is not None and "silent_omission" in err

    # 2. detect_visual_parse_silent_error checks microscopy and mixed
    assert (
        detect_visual_parse_silent_error(ChartParseResult(content=""), "microscopy")
        == "empty_chart_content"
    )
    assert (
        detect_visual_parse_silent_error(TableParseResult(content=""), "mixed")
        == "empty_table_content"
    )
    assert (
        detect_visual_parse_silent_error(
            ChartParseResult(content="| a |\n|---|\n| 1 |"), "microscopy"
        )
        is None
    )

    # 3. reconcile_manifest prevents two visuals from claiming the same merged_from ID
    phs = [
        PlaceholderItem(id="Table_1", caption="Table 1", page=1),
        PlaceholderItem(id="Table_1_dup2", caption="Table 1 cont", page=2),
        PlaceholderItem(id="Table_2", caption="Table 2", page=3),
    ]
    raw_m = Manifest(
        visuals=[
            ManifestVisual(
                id="Table_1",
                type="table",
                pages=[1],
                merged_from=["Table_1_dup2"],
                description="T1",
            ),
            ManifestVisual(
                id="Table_2",
                type="table",
                pages=[3],
                merged_from=["Table_1_dup2"],
                description="T2",
            ),
        ]
    )
    rec_m = reconcile_manifest(raw_m, phs, total_pages=3)
    by_id = {v.id: v for v in rec_m.visuals}
    assert by_id["Table_1"].merged_from == ["Table_1_dup2"]
    assert by_id["Table_2"].merged_from == []
    assert by_id["Table_2"].pages == [3]

    # 4. 0x0 PDF page does not raise ZeroDivisionError in run_render_pages_with_visuals
    from unittest.mock import MagicMock

    pdf_path = tmp_path / "zero.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    fake_page = SimpleNamespace(rect=fitz.Rect(0, 0, 0, 0))
    fake_doc = MagicMock()
    fake_doc.__len__.return_value = 1
    fake_doc.load_page.return_value = fake_page
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.manifest_visuals.fitz.open", lambda *_a, **_kw: fake_doc
    )
    am = ArtifactManager("zero_doc", base_dir=tmp_path / "ing")
    rendered = run_render_pages_with_visuals(
        pdf_path,
        [PlaceholderItem(id="Fig_1", caption="F1", page=1)],
        am,
        SimpleNamespace(gemini=None, execution=None),
    )
    assert rendered == {1}


@pytest.mark.unit
def test_batch13_bug063_mismatch_flagged_smiles_reload_order_and_run_render(
    tmp_path: Path,
) -> None:
    (
        "BUG-063: parens/colons in labels, sorted element glob with any(mismatch), and run_render "
        "summary count."
    )
    from ae.ingestion.parsers.gemini.schemas import PipelineSummary
    from ae.ingestion.parsers.gemini.stages.render_markdown import run_render
    from ae.ingestion.service import _count_mismatch_flagged_from_markdown

    # 1. Parentheses and colons in entity labels inside oracle_notes
    md_notes = (
        "| **(R)-1a** | `CCO` |\n"
        "<!-- oracle_notes: (R)-1a: mismatch_flagged (Formula mismatch); "
        "2a (trans): mismatch_flagged (IUPAC mismatch; note2); "
        "3a:b: mismatch_flagged (Cross-visual conflict) -->"
    )
    assert _count_mismatch_flagged_from_markdown(md_notes) == 3

    # 2. run_render computes summary.mismatch_flagged_smiles
    am = ArtifactManager("render_mm", base_dir=tmp_path / "ing")
    am.save_json(am.placeholders_json_path, [{"id": "Scheme_1", "caption": "S1"}])
    raw_md = '<visual id="Scheme_1" />'
    manifest = Manifest(
        visuals=[
            ManifestVisual(id="Scheme_1", type="molecular_structure", pages=[1], description="S1")
        ]
    )
    parsed = {
        "Scheme_1": MolecularParseResult(
            entities=[
                ChemicalEntity(label="(R)-1a", smiles="CCO", provenance_status="mismatch_flagged"),
                ChemicalEntity(label="2b", smiles="CCC", provenance_status="verified_exact"),
            ]
        )
    }
    _, summary = run_render(raw_md, manifest, parsed, am)
    assert summary.mismatch_flagged_smiles == 1
    persisted = PipelineSummary.model_validate(am.load_json(am.summary_json_path))
    assert persisted.mismatch_flagged_smiles == 1


# ============================================================================
# Fix Batch 14 (BUG-052, BUG-061, BUG-062, BUG-064, BUG-065)
# ============================================================================


@pytest.mark.unit
def test_batch14_bug052_compare_field_values_via_validator_forwards_registry() -> None:
    """BUG-052: compare_field_values_via_validator passes registry in canonicalize branch."""
    from ae.core.schema.config import FieldValidatorSpec
    from ae.core.schema.validators import (
        FieldValidationResult,
        FieldValidatorRegistry,
        compare_field_values_via_validator,
    )

    isolated_reg = FieldValidatorRegistry()

    def _custom_upper(value: Any, *, canonicalize: bool = False, **_: Any) -> FieldValidationResult:
        s = str(value).strip()
        if not s:
            return FieldValidationResult(valid=False, value=value, error="empty")
        return FieldValidationResult(valid=True, value=s.upper() if canonicalize else value)

    isolated_reg.register("batch14_custom_upper", _custom_upper)
    spec = FieldValidatorSpec(name="batch14_custom_upper")

    assert compare_field_values_via_validator(spec, "abc", "ABC", registry=isolated_reg) == (
        True,
        None,
    )
    assert compare_field_values_via_validator(spec, "abc", "xyz", registry=isolated_reg) == (
        False,
        "canonical_mismatch",
    )


@pytest.mark.unit
def test_batch14_bug061_retry_preserves_full_doc_text_and_trust_drawing_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-061: retry _call_verify_oracle preserves full_doc_text; trust_drawing accepts valid "
        "fix & resets."
    )
    from unittest.mock import MagicMock

    from ae.core.config.optimization_settings import (
        GeminiDefaultsConfig,
        GeminiParserConfig,
        IngestionConfig,
    )
    from ae.ingestion.parsers.gemini.stages import ocsr_oracle
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
        SmilesCorrectionItem,
        SmilesCorrectionResponse,
        validate_and_correct_entities,
    )

    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", {})
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: None)

    cfg = IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )

    # 1. Markush -> concrete retry must still receive full_doc_text in _call_verify_oracle
    full_doc = "Experimental Section\n\nCompound 5a: white solid, HRMS calcd for C10H14N2O."
    mk_ent = ChemicalEntity(
        label="5a",
        smiles="[*:1]CCO",
        attachment_points=[],
    )
    client_mk = MagicMock()
    client_mk.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="5a", corrected_smiles="CCO")]
    )
    updated_mk, _ = validate_and_correct_entities(
        entities=[mk_ent],
        crop_paths=[],
        client=client_mk,
        config=cfg,
        max_attempts=1,
        context="",
        full_doc_text=full_doc,
    )
    assert updated_mk[0].smiles == "CCO"
    assert updated_mk[0].provenance_status == "mismatch_flagged"
    assert "Formula mismatch" in (updated_mk[0].oracle_notes or "")

    # 2. VLM fixes typo (CCO -> CCCO) AND sets trust_drawing=True against conflicting prose
    ent_fix = ChemicalEntity(label="5a", smiles="CCO")
    client_fix = MagicMock()
    client_fix.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(
                label="5a",
                corrected_smiles="CCCO",
                trust_drawing=True,
                prose_conflict_reason="Prose C10H20O belongs to another product",
            )
        ]
    )
    updated_fix, repl_fix = validate_and_correct_entities(
        entities=[ent_fix],
        crop_paths=[],
        client=client_fix,
        config=cfg,
        max_attempts=1,
        context="Compound 5a HRMS calcd for C10H20O.",
    )
    assert updated_fix[0].smiles == "CCCO"
    assert repl_fix.get("CCO") == "CCCO"
    assert updated_fix[0].provenance_status == "mismatch_flagged"
    assert "rejected" not in (updated_fix[0].oracle_notes or "")

    # 3. Attempt 1 trust_drawing=True (invalid) -> Attempt 2 trust_drawing=False clears stickiness
    monkeypatch.setattr(
        ocsr_oracle,
        "_OPSIN_CACHE",
        {("2-chloroethanol", False): "ClCCO"},
    )
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: "/fake/java")
    ent_reset = ChemicalEntity(label="37", smiles="CCC")
    client_reset = MagicMock()
    client_reset.generate_structured.side_effect = [
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(
                    label="37",
                    corrected_smiles="INVALID(((",
                    trust_drawing=True,
                    prose_conflict_reason="temporary guess",
                )
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(
                    label="37",
                    corrected_smiles="CCCN",
                    trust_drawing=False,
                )
            ]
        ),
    ]
    updated_reset, _ = validate_and_correct_entities(
        entities=[ent_reset],
        crop_paths=[],
        client=client_reset,
        config=cfg,
        max_attempts=2,
        context="### 4.1. 2-chloroethanol (37)\n\nCompound 37 HRMS calcd for C2H5ClO.",
    )
    # Because attempt 2 set trust_drawing=False, deterministic override must run and fix to OCCCl
    assert updated_reset[0].smiles == "OCCCl"
    assert updated_reset[0].provenance_status == "verified_exact"


@pytest.mark.unit
def test_batch14_bug062_full_doc_fallback_and_complex_without_inchikey(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-062: full_doc_text skips unanchored first/last para; complex without InChIKey flags "
        "conflict."
    )
    from ae.ingestion.parsers.gemini.stages import ocsr_oracle
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
        OracleFinding,
        _parse_oracle_mol,
        reverify_entity_with_finding,
        substructure_violations,
        verify_entities_with_oracle,
    )

    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", {})
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: None)

    # 1. Unanchored formula in Abstract (para 0) and Conclusion (last para) must not bind to "5a"
    full_doc = (
        "Abstract: A potent lead showed HRMS calcd for C10H14N2O.\n\n"
        "Results: Compound 5a was isolated as a solid.\n\n"
        "Conclusion: Final probe confirmed HRMS calcd for C20H30O2."
    )
    ent = ChemicalEntity(label="5a", smiles="CCO")
    findings = verify_entities_with_oracle([ent], context="", full_doc_text=full_doc)
    assert findings[0].expected_formulas == []
    assert ent.provenance_status == "unverified_valid"

    # 2. Coordination complex with empty InChIKey + conflicting expected_smiles must fail reverify
    complex_smi = "c1ccnc1[Pt](Cl)Cl"
    ent_pt = ChemicalEntity(label="Pt1", smiles=complex_smi)
    finding_pt = OracleFinding(
        label="Pt1",
        expected_iupac="ethanol",
        expected_smiles="CCO",
        expected_inchi_key="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
    )
    reverified = reverify_entity_with_finding(
        ent_pt,
        finding_pt,
        allow_coordination_complexes=True,
    )
    assert reverified.connectivity_conflict is True
    assert reverified.passed is False
    assert reverified.provenance_status == "mismatch_flagged"

    # 3. substructure_violations parses expected_smiles with allow_coordination_complexes=True
    mol_pt = _parse_oracle_mol(complex_smi, allow_coordination_complexes=True)
    assert mol_pt is not None
    finding_pt_match = OracleFinding(
        label="Pt1",
        expected_iupac="platinum complex",
        expected_smiles=complex_smi,
    )
    assert (
        substructure_violations(mol_pt, finding_pt_match, allow_coordination_complexes=True) == []
    )
    finding_pt_diff = OracleFinding(
        label="Pt1",
        expected_iupac="ethanol",
        expected_smiles="CCO",
        expected_inchi_key="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
    )
    assert (
        substructure_violations(mol_pt, finding_pt_diff, allow_coordination_complexes=True) != []
    )


@pytest.mark.unit
def test_batch14_bug064_coordination_consistency_dative_and_partial_stereo() -> None:
    (
        "BUG-064: coordination cross-visual consistency, dative/covalent equivalence, element-wise "
        "stereo."
    )
    from ae.core.schema.domain_validators.chemistry import compare_smiles_values
    from ae.ingestion.service import check_cross_visual_label_consistency

    # 1. Cross-visual label consistency on partially sanitized coordination complexes
    fc_a = ChemicalEntity(label="Complex 1a", smiles="c12c3c4c5c1[Fe]23456789c1c6c7c8c91")
    fc_b = ChemicalEntity(label="Complex 1a", smiles="c12c3c4c5c1[Fe]23456789c1c6c7c8c91")
    assert (
        check_cross_visual_label_consistency(
            {"Scheme_1": [fc_a], "Table_1": [fc_b]},
            allow_coordination_complexes=True,
        )
        == set()
    )

    pt_a = ChemicalEntity(label="Complex 2a", smiles="c1ccnc1[Pt](Cl)Cl")
    pt_other = ChemicalEntity(label="Complex 2a", smiles="c1ccnc1[Pt](Br)Br")
    flagged = check_cross_visual_label_consistency(
        {"Scheme_1": [pt_a], "Table_1": [pt_other]},
        allow_coordination_complexes=True,
    )
    assert flagged == {"Scheme_1", "Table_1"}
    assert pt_a.provenance_status == "mismatch_flagged"
    assert pt_other.provenance_status == "mismatch_flagged"

    # 2. Dative vs covalent bond equivalence in compare_smiles_values
    assert compare_smiles_values(
        "N->[Pt](<-N)(Cl)Cl",
        "N[Pt](N)(Cl)Cl",
        allow_coordination_complexes=True,
    ) == (True, None)
    assert compare_smiles_values(
        "N->[Pt](<-N)(Cl)Cl",
        "N[Pt](N)(Cl)Cl",
        isomeric=False,
        allow_coordination_complexes=True,
    ) == (True, None)
    assert compare_smiles_values(
        "N->[Pt](<-N)(Cl)Cl",
        "N[Pt](N)(Cl)Br",
        allow_coordination_complexes=True,
    ) == (False, "topology_mismatch")

    # 3. Element-wise stereo comparison under ignore_unassigned_stereo=True
    assert compare_smiles_values(
        "C[C@H](Cl)C(C)Cl",
        "C[C@H](Cl)[C@H](C)Cl",
        ignore_unassigned_stereo=True,
    ) == (True, None)
    assert compare_smiles_values(
        "C[C@H](Cl)CC(F)Br",
        "C[C@@H](Cl)C[C@H](F)Br",
        ignore_unassigned_stereo=True,
    ) == (False, "stereo_diff")
    assert compare_smiles_values(
        "C/C=C/C(F)Cl",
        "CC=C[C@H](F)Cl",
        ignore_unassigned_stereo=True,
    ) == (True, None)
    assert compare_smiles_values(
        "C/C=C/C(F)Cl",
        "C/C=C\\[C@H](F)Cl",
        ignore_unassigned_stereo=True,
    ) == (False, "stereo_diff")


@pytest.mark.unit
def test_batch14_bug065_empty_item_error_and_key_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-065: resolve_iupac_batch reports empty iupac_name items; opsin_runner avoids "
        "key_for_name collision."
    )
    import sys
    import threading
    import types
    from collections import OrderedDict

    from ae.core.schema.domain_tools import chemistry
    from ae.core.schema.domain_tools.opsin_runner import resolve_names_via_py2opsin

    chemistry._IUPAC_CACHE.clear()
    chemistry._IUPAC_NEGATIVE_CACHE.clear()
    monkeypatch.setattr(chemistry.shutil, "which", lambda _cmd: "/fake/java")
    monkeypatch.setitem(
        sys.modules,
        "py2opsin",
        types.SimpleNamespace(
            py2opsin=lambda names, **_kw: ["CCO" if n == "ethanol" else "" for n in names]
        ),
    )
    try:
        res = chemistry.resolve_iupac_batch(
            items=[
                {"compound_id": "5a", "iupac_name": ""},
                {"compound_id": "5b", "iupac_name": "ethanol"},
            ]
        )
        assert res["resolved"] == [
            {"iupac_name": "ethanol", "smiles": "CCO", "compound_id": "5b"}
        ]
        assert len(res["errors"]) == 1
        assert res["errors"][0]["compound_id"] == "5a"
        assert res["errors"][0]["error"]
    finally:
        chemistry._IUPAC_CACHE.clear()
        chemistry._IUPAC_NEGATIVE_CACHE.clear()

    # Two distinct cache_keys sharing the same name must both be recorded in parse_errors and
    # negative_cache
    cache: OrderedDict[Any, Any] = OrderedDict()
    neg_cache: OrderedDict[Any, str] = OrderedDict()
    out = resolve_names_via_py2opsin(
        [(("bad_name", False), "bad_name"), (("bad_name", True), "bad_name")],
        cache=cache,
        cache_lock=threading.Lock(),
        max_cache_size=16,
        negative_cache=neg_cache,
        ensure_java_fn=lambda: "/fake/java",
    )
    assert ("bad_name", False) in out.parse_errors
    assert ("bad_name", True) in out.parse_errors
    assert ("bad_name", False) in neg_cache
    assert ("bad_name", True) in neg_cache


@pytest.mark.unit
def test_batch15_bug051_extraction_repository_zero_records_null_json_and_service_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (
        "BUG-051: ExtractionRepository preserves valid 0-record docs, rejects null/scalar JSON "
        "cleanly, and skips service files."
    )
    import logging

    from ae.core.exceptions import InvalidDataFormatError
    from ae.core.storage.extractions import ExtractionRepository

    class _Rec(BaseModel):
        compound_id: str

    repo = ExtractionRepository()

    # 1. Valid 0-record documents + service files
    ok_dir = tmp_path / "valid"
    ok_dir.mkdir()
    (ok_dir / "empty_doc.json").write_text(
        json.dumps({"extraction": {"records": []}}), encoding="utf-8"
    )
    (ok_dir / "empty_list.json").write_text("[]", encoding="utf-8")
    (ok_dir / "non_empty.json").write_text(
        json.dumps({"extraction": {"records": [{"compound_id": "1a"}]}}), encoding="utf-8"
    )
    (ok_dir / "run_summary.json").write_text(
        json.dumps({"total_documents": 2, "extractions_saved": 2}), encoding="utf-8"
    )
    (ok_dir / "agent_1.meta.json").write_text(
        json.dumps({"model_version": "v1"}), encoding="utf-8"
    )

    with caplog.at_level(logging.WARNING):
        loaded = repo.load(ok_dir, record_model=_Rec, strict=True)

    assert "empty_doc" in loaded
    assert loaded["empty_doc"] == []
    assert "empty_list" in loaded
    assert loaded["empty_list"] == []
    assert [r.compound_id for r in loaded["non_empty"]] == ["1a"]
    assert "run_summary" not in loaded
    assert "agent_1.meta" not in loaded
    assert not any("No records found" in rec.message for rec in caplog.records)

    # 2. null / scalar JSON must raise InvalidDataFormatError in strict=True (not TypeError)
    null_dir = tmp_path / "null_json"
    null_dir.mkdir()
    (null_dir / "MixedCase_extraction.json").write_text("null", encoding="utf-8")
    with pytest.raises(InvalidDataFormatError):
        repo.load(null_dir, record_model=_Rec, strict=True)

    scalar_dir = tmp_path / "scalar_json"
    scalar_dir.mkdir()
    (scalar_dir / "scalar.json").write_text("123", encoding="utf-8")
    with pytest.raises(InvalidDataFormatError):
        repo.load(scalar_dir, record_model=_Rec, strict=True)

    # 3. strict=False normalizes failed document key consistently (e.g., strips _extraction suffix)
    loaded_nonstrict = repo.load(null_dir, record_model=_Rec, strict=False)
    assert loaded_nonstrict == {"mixedcase": []}


@pytest.mark.unit
def test_batch15_bug067_source_tracking_repair_local_and_max_retries_zero(
    tmp_path: Path,
) -> None:
    (
        "BUG-067: source_tracking_policy='repair' repairs ungrounded records locally without full "
        "regen and degrades safely on max_retries=0."
    )
    from unittest.mock import MagicMock

    class _Rec(BaseModel):
        compound_id: str
        mic_ug_ml: float

    class _Out(BaseModel):
        records: List[_Rec] = Field(default_factory=list)

    # 1. 30 records with 1 ungrounded anchor + max_retries=0 -> local source_evidence repair
    # succeeds without full regeneration
    doc_lines = ["<!-- document_id: doc_30 -->"]
    for i in range(30):
        doc_lines.append(f"Compound C{i:02d} showed MIC = {i + 1} ug/mL in assay.")
    doc_30 = "\n".join(doc_lines)

    full_calls = 0
    local_repair_calls = 0

    class _FakeModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            nonlocal full_calls, local_repair_calls
            if "repairs" in self.schema.model_fields:
                local_repair_calls += 1
                item_cls = self.schema.model_fields["repairs"].annotation.__args__[0]
                last_msg = str(messages[-1].content)
                assert "index 14" in last_msg
                assert "index 0" not in last_msg
                return self.schema(
                    repairs=[
                        item_cls(
                            index=14,
                            source_evidence="Compound C14 showed MIC = 15 ug/mL",
                        )
                    ]
                )
            full_calls += 1
            inner = self.schema.model_fields["records"].annotation.__args__[0]
            recs = []
            for i in range(30):
                ev = (
                    "completely fabricated non-existent text"
                    if i == 14
                    else f"Compound C{i:02d} showed MIC = {i + 1} ug/mL"
                )
                recs.append(
                    inner(compound_id=f"C{i:02d}", mic_ug_ml=float(i + 1), source_evidence=ev)
                )
            return self.schema(records=recs)

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _FakeModel(schema)

    graph = ExtractionGraph(
        llm=llm,
        output_model=_Out,
        max_tool_iterations=0,
        ingestion_dir=tmp_path,
        max_retries=0,
        retry_delay=0.0,
        enable_source_tracking=True,
        source_tracking_policy="repair",
    )
    out = graph.run(document_text=doc_30, doc_id="doc_30")
    assert len(out["extracted_data"].records) == 30
    assert full_calls == 1
    assert local_repair_calls == 1
    report = graph.get_last_source_tracking("doc_30")
    assert report is not None
    assert report["grounded_count"] == 30
    assert report["ungrounded_count"] == 0

    # 2. 1 of 1 ungrounded record with max_retries=0 degrades to warn instead of crashing
    class _SingleFailModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, _messages: Any) -> Any:
            inner = self.schema.model_fields["records"].annotation.__args__[0]
            return self.schema(
                records=[
                    inner(
                        compound_id="C00",
                        mic_ug_ml=1.0,
                        source_evidence="totally fabricated quote xyz",
                    )
                ]
            )

    llm_single = MagicMock()
    llm_single.with_structured_output.side_effect = lambda schema: _SingleFailModel(schema)
    graph_single = ExtractionGraph(
        llm=llm_single,
        output_model=_Out,
        max_tool_iterations=0,
        ingestion_dir=tmp_path,
        max_retries=0,
        retry_delay=0.0,
        enable_source_tracking=True,
        source_tracking_policy="repair",
    )
    out_single = graph_single.run(document_text=doc_30, doc_id="doc_single_0")
    assert len(out_single["extracted_data"].records) == 1
    rep_single = graph_single.get_last_source_tracking("doc_single_0")
    assert rep_single is not None
    assert rep_single["ungrounded_count"] == 1


@pytest.mark.unit
def test_batch15_bug068_check_source_grounding_roman_false_positives_and_s_prefix() -> None:
    (
        "BUG-068: check_source_grounding avoids Roman-letter English word FP ('table id') and "
        "supports S-prefix ('Table S1')."
    )
    from ae.extraction.sanity import check_source_grounding

    class _Rec(BaseModel):
        compound_id: str

    doc = (
        "The table id is unique and figure mid section shows a chart mix. "
        "See Table S1, Scheme S2, Fig. S3, and Table IV for details."
    )
    recs = [_Rec(compound_id=f"c{i}") for i in range(8)]
    evs = [
        # False positives in buggy code (Roman-letter English words)
        "Table id completely fabricated nonsense xyz",
        "figure mid invented claim abc",
        "chart mix hallucinated source qrs",
        "Table ID totally bogus ref",
        # Valid Supporting Information & Roman numeral refs
        "Table S1, entry 999",
        "Scheme S2, compound 55",
        "Fig. S3, panel b",
        "Table IV, row 12",
    ]
    rep = check_source_grounding(recs, evs, document_text=doc)
    assert rep["total_records"] == 8
    assert rep["grounded_count"] == 4
    assert rep["ungrounded_count"] == 4
    assert rep["ungrounded_indices"] == [0, 1, 2, 3]


# ============================================================================
# Fix Batch 17: BUG-078, BUG-079, BUG-082, BUG-083
# ============================================================================


@pytest.mark.unit
def test_batch17_bug078_hitl_residual_recompute_bypasses_zero_delta_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-078: After HITL needs_doc_recompute in residual mode, zero_delta_skip must NOT bypass "
        "generalization."
    )
    from ae.semantic_optimization.steps.residual_analysis import ResidualBatchSummary

    ctx, _ = _setup_semopt_context(tmp_path, num_docs=2, num_columns=2, harmonize_prompt=False)
    gen_prompt_path = ctx.generated_prompt_path
    assert gen_prompt_path is not None

    gen_calls: List[Dict[str, Any]] = []
    res_calls: List[List[str]] = []
    eval_calls: List[int] = []
    recomputed_once = False

    def _fake_residual(c: RunContext) -> ResidualBatchSummary:
        res_calls.append(list(c.doc_ids))
        if len(res_calls) == 1:
            return ResidualBatchSummary(
                residual_doc_ids=["doc_02"],
                affected_scopes={"rows"},
            )
        # Recompute pass after HITL edit hits F1=1.0 -> is_zero_delta=True
        return ResidualBatchSummary(zero_delta_doc_ids=["doc_02"])

    def _fake_generalization(c: RunContext, changed_scopes: Optional[set[str]] = None) -> bool:
        nonlocal recomputed_once
        gen_calls.append(
            {
                "iter": c.current_iteration,
                "changed_scopes": changed_scopes,
                "doc_ids": list(c.doc_ids),
            }
        )
        iter_num = c.current_iteration
        row_p = c.artifacts.get_path("generalization", "", "rows.json", iteration=iter_num)
        col_p = c.artifacts.get_path(
            "generalization", "columns", "record_id.json", iteration=iter_num
        )
        row_p.parent.mkdir(parents=True, exist_ok=True)
        col_p.parent.mkdir(parents=True, exist_ok=True)
        if iter_num == 2 and not recomputed_once:
            recomputed_once = True
            # Mirror generalization.py: unlink iter_k artifacts before returning True for doc
            # recompute
            if row_p.exists():
                row_p.unlink()
            if col_p.exists():
                col_p.unlink()
            setattr(c, "_recompute_doc_ids", ["doc_02"])
            return True
        row_p.write_text('{"Row_Instantiation_Trigger_generalized": "Per row"}', encoding="utf-8")
        col_p.write_text('{"Semantic_Core_generalized": "ID"}', encoding="utf-8")
        gen_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        gen_prompt_path.write_text(f"Prompt iter {iter_num}", encoding="utf-8")
        return False

    def _fake_eval(self: Any, state: Dict[str, Any]) -> Dict[str, Any]:
        # Replicate zero_delta_iteration fast-forward check from _evaluate_val
        assert not state.get("zero_delta_iteration"), (
            "zero_delta_iteration must be False after HITL recompute!"
        )
        iter_num = state["current_iteration"]
        eval_calls.append(iter_num)
        return {
            "val_f1_history": state["val_f1_history"] + [0.80 if iter_num == 1 else 0.96],
            "raw_val_f1_history": state.get("raw_val_f1_history", [])
            + [0.80 if iter_num == 1 else 0.96],
            "val_strict_f1_history": state.get("val_strict_f1_history", [])
            + [0.80 if iter_num == 1 else 0.96],
            "val_per_field_history": state.get("val_per_field_history", []) + [{}],
            "best_f1": 0.80 if iter_num == 1 else 0.96,
            "best_strict_f1": 0.80 if iter_num == 1 else 0.96,
            "best_prompt": f"Prompt iter {iter_num}",
            "best_iteration": iter_num,
        }

    monkeypatch.setattr("ae.semantic_optimization.graph.run_positive_analysis", lambda _c: None)
    monkeypatch.setattr("ae.semantic_optimization.graph.run_negative_analysis", lambda _c: None)
    monkeypatch.setattr("ae.semantic_optimization.graph.run_residual_analysis", _fake_residual)
    monkeypatch.setattr("ae.semantic_optimization.graph.run_generalization", _fake_generalization)
    monkeypatch.setattr(SemanticOptimizationGraph, "_evaluate_val", _fake_eval)

    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=["doc_01", "doc_02"],
        val_doc_ids=["val_01"],
        f1_threshold=0.95,
        initial_docs=1,
        step_size=1,
        min_train_docs=1,
    )
    final_state = graph.run()

    assert len(res_calls) == 2
    assert res_calls[1] == ["doc_02"]
    # Generalization MUST run once for iter 1 and TWICE for iter 2 (initial + after HITL recompute)
    iter2_gens = [g for g in gen_calls if g["iter"] == 2]
    assert len(iter2_gens) == 2
    assert iter2_gens[1]["changed_scopes"] is None
    assert eval_calls == [1, 2]
    assert final_state["best_f1"] == pytest.approx(0.96)
    assert ctx.artifacts.get_path("generalization", "", "rows.json", iteration=2).exists()
    assert ctx.artifacts.get_path(
        "generalization", "columns", "record_id.json", iteration=2
    ).exists()


@pytest.mark.unit
def test_batch17_bug079_schema_refinement_guardrails() -> None:
    """BUG-079: Close 5 guardrails gaps in schema_refinement.py."""
    from ae.semantic_optimization.models import FieldConstraintProposal, SchemaRefinementOutput
    from ae.semantic_optimization.steps.schema_refinement import (
        _is_value_explicit_in_prompt,
        apply_schema_refinements,
        build_column_profiles,
    )

    cfg = SchemaConfig(
        name="guardrails",
        fields={
            "cat": FieldSpec(type=str, required=False),
            "target_relation": FieldSpec(type=str, required=False),
            "score": FieldSpec(type=float, required=False),
            "eu_val": FieldSpec(type=float, required=False, decimal_separator=","),
        },
        compare_fields=["cat", "target_relation", "score", "eu_val"],
    )

    # 1. active_norm_ids=set() must NOT leak val/test rows from df_gt
    df_gt = pd.DataFrame(
        {
            "pdf": ["val_1", "test_1"],
            "cat": ["alpha", "beta"],
            "target_relation": ["=", ">"],
            "score": [10.0, 20.0],
            "eu_val": ["0,25", "1,50"],
        }
    )
    empty_profiles = build_column_profiles(
        df_gt=df_gt,
        schema_config=cfg,
        active_norm_ids=set(),
        id_col="pdf",
        compiled_columns={},
    )
    assert empty_profiles["cat"]["total_rows"] == 0
    assert empty_profiles["cat"]["active_docs_count"] == 0
    assert empty_profiles["cat"]["all_observed_values"] == []

    # 2. non_null_count == 0 across 4 active docs must NOT close enum or accept numeric bounds
    df_all_nan = pd.DataFrame(
        {
            "pdf": ["d1", "d2", "d3", "d4"],
            "cat": [None, None, "", None],
            "target_relation": ["=", ">", "=", "="],
            "score": [None, None, None, None],
            "eu_val": ["0,25", "0,50", "1,00", "1,50"],
        }
    )
    profiles = build_column_profiles(
        df_gt=df_all_nan,
        schema_config=cfg,
        active_norm_ids={"d1", "d2", "d3", "d4"},
        id_col="pdf",
        compiled_columns={},
    )
    assert profiles["cat"]["non_null_count"] == 0
    assert profiles["eu_val"]["numeric_min"] == pytest.approx(0.25)
    assert profiles["eu_val"]["numeric_max"] == pytest.approx(1.50)

    # 3. 1-char '-' in bulleted prompt must NOT count as explicit grounding unless quoted
    bulleted_prompt = "CAT\n\nInclude:\n- Extract category if present.\n"
    assert _is_value_explicit_in_prompt("-", bulleted_prompt) is False
    assert _is_value_explicit_in_prompt("-", "CAT\n\nUse '-' when missing.\n") is True

    # 4. Uppercase field_name in proposal ('TARGET_RELATION') must match 'target_relation'
    # 5. Numeric bounds without obs_min/obs_max ('score') must be blocked, while eu_val decimal
    # commas work
    proposal = SchemaRefinementOutput(
        fields=[
            FieldConstraintProposal(
                field_name="cat",
                description="Category",
                is_closed_enum=True,
                choices=["HALLUCINATED_A", "HALLUCINATED_B"],
            ),
            FieldConstraintProposal(
                field_name="TARGET_RELATION",
                description="Uppercase proposal description",
                is_closed_enum=True,
                choices=["=", ">"],
            ),
            FieldConstraintProposal(
                field_name="score",
                description="Score",
                min_value=0.0,
                max_value=10.0,
            ),
            FieldConstraintProposal(
                field_name="eu_val",
                description="EU float",
                min_value=0.0,
                max_value=5.0,
            ),
        ]
    )
    refined = apply_schema_refinements(
        cfg,
        proposal,
        profiles,
        min_enum_doc_support=4,
        prompt_text="TARGET_RELATION\n\nAllowed: '=', '>'.\n",
    )
    assert refined.fields["cat"].choices is None
    assert refined.fields["score"].min_value is None
    assert refined.fields["score"].max_value is None
    assert refined.fields["eu_val"].min_value == pytest.approx(0.0)
    assert refined.fields["eu_val"].max_value == pytest.approx(5.0)
    assert refined.fields["target_relation"].description == "Uppercase proposal description"
    assert refined.fields["target_relation"].choices == ["=", ">"]


@pytest.mark.unit
def test_batch17_bug082_wide_64_col_batching_schema_audit_harmonization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-082: SchemaConstraintInference, PromptContradictionAudit, and PromptHarmonization "
        "batch 64+ cols."
    )
    from ae.semantic_optimization.models import (
        FieldConstraintProposal,
        SchemaRefinementOutput,
    )
    from ae.semantic_optimization.steps.schema_refinement import run_schema_refinement

    wide_spec = make_wide_schema_fields(64, include_complex=False)
    # Replace first two attrs with coupled value/units fields to verify coupled grouping
    ctx, ds = _setup_semopt_context(
        tmp_path,
        num_docs=2,
        extra_fields=wide_spec,
        harmonize_prompt=True,
    )
    ctx.column_batch_size = 10
    ctx.infer_schema_constraints = True
    ctx.compile_column_rules_to_schema_descriptions = False
    ctx.current_iteration = 1

    # Clear descriptions on attr_* so fill-when-empty applies batched descriptions to
    # generated_schema.yaml
    base_schema = load_schema_from_yaml(ctx.schema_path)
    for fname, fspec in base_schema.fields.items():
        if fname.startswith("attr_"):
            fspec.description = None
    save_schema_to_yaml(base_schema, ctx.schema_path)
    ctx._schema = None

    # Seed minimal 01_positive and 03_negative artifacts for all 64 fields
    fields = list(wide_spec["compare_fields"])
    assert len(fields) == 64
    for doc_id in ds["doc_ids"]:
        pos_row_p = ctx.artifacts.get_path("positive", "rows", f"{doc_id}.json", iteration=None)
        pos_row_p.parent.mkdir(parents=True, exist_ok=True)
        pos_row_p.write_text(
            PositiveRowsOutput(
                rows=[
                    RowAnalysis(
                        row_id="row_1",
                        Row_Instantiation_Trigger_class="Single_Entity",
                        Row_Instantiation_Trigger_description="One row",
                        Entity_System_Role_class="Target",
                        Entity_System_Role_description="Target",
                        Entity_Filtration_Boundary_class="Exhaustive_Set",
                        Entity_Filtration_Boundary_description="All",
                    )
                ]
            ).model_dump_json(),
            encoding="utf-8",
        )
        pos_col_p = ctx.artifacts.get_path(
            "positive", "columns", f"{doc_id}_row_1.json", iteration=None
        )
        pos_col_p.parent.mkdir(parents=True, exist_ok=True)
        pos_col_p.write_text(PositiveColumnsOutput(fields=[]).model_dump_json(), encoding="utf-8")

    schema_inf_batches: List[List[str]] = []
    audit_batches: List[List[str]] = []
    harm_batches: List[List[str]] = []
    upper_fields = {f.upper() for f in fields}

    from ae.semantic_optimization.steps.generalization import parse_prompt_sections

    def _extract_field_keys(draft: str) -> List[str]:
        return [
            k
            for k, _ in parse_prompt_sections(draft, known_upper_fields=upper_fields)
            if k in upper_fields
        ]

    def _fake_schema_inf(**kw: Any) -> SimpleNamespace:
        prof_dict = json.loads(kw["column_profiles"])
        batch_keys = list(prof_dict.keys())
        schema_inf_batches.append(batch_keys)
        return SimpleNamespace(
            refinement=SchemaRefinementOutput(
                fields=[
                    FieldConstraintProposal(
                        field_name=f,
                        description=f"Batched description for {f}",
                    )
                    for f in batch_keys
                ]
            )
        )

    def _fake_audit(**kw: Any) -> SimpleNamespace:
        batch_keys = _extract_field_keys(str(kw["draft_prompt"]))
        audit_batches.append(batch_keys)
        return SimpleNamespace(audit=PromptContradictionAuditOutput(contradictions=[]))

    def _fake_harm(**kw: Any) -> SimpleNamespace:
        draft = str(kw["draft_prompt"])
        batch_keys = _extract_field_keys(draft)
        harm_batches.append(batch_keys)
        # Batch 1 updates RECORD SELECTION; Batch 2 echoes draft_prompt unchanged
        if len(harm_batches) == 1:
            updated_draft = draft.replace(
                "Extract one record per valid target instance",
                "Extract one record per harmonized target instance",
            )
            return SimpleNamespace(
                harmonization=PromptHarmonizationOutput(harmonized_prompt=updated_draft)
            )
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(harmonized_prompt=draft)
        )

    routes = {
        "RowGeneralization": lambda **_kw: SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="valid target instance",
                Instructions=RowInstructions(
                    Row_Inclusion_Instructions=["Extract one record per valid target instance"]
                ),
            )
        ),
        "ColumnGeneralization": lambda **kw: SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Core for {kw['field_name']}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Extract {kw['field_name']}"]
                ),
            )
        ),
        "PromptContradictionAudit": _fake_audit,
        "PromptHarmonization": _fake_harm,
        "SchemaConstraintInference": _fake_schema_inf,
    }
    monkeypatch.setattr(dspy, "Predict", make_dspy_predict_router(routes))

    run_generalization(ctx)

    # All 3 finishing calls MUST be batched (7 batches for 64 cols with batch_size=10)
    assert len(audit_batches) >= 7
    assert all(len(b) <= 10 for b in audit_batches)
    assert sorted(k for b in audit_batches for k in b) == sorted(upper_fields)

    assert len(harm_batches) >= 7
    assert all(len(b) <= 10 for b in harm_batches)
    assert sorted(k for b in harm_batches for k in b) == sorted(upper_fields)
    # Coupled fields metric_a_value and metric_a_unit must stay in the same harmonization batch
    if "METRIC_A_VALUE" in upper_fields and "METRIC_A_UNIT" in upper_fields:
        assert any(
            "METRIC_A_VALUE" in b and "METRIC_A_UNIT" in b for b in harm_batches
        )

    assert len(schema_inf_batches) == 7
    assert all(len(b) <= 10 for b in schema_inf_batches)
    assert sorted(k for b in schema_inf_batches for k in b) == sorted(fields)

    # Batch 1's RECORD SELECTION edit must NOT be overwritten by Batch 2 echoing draft_prompt
    final_prompt = ctx.generated_prompt_path.read_text(encoding="utf-8")
    assert "Extract one record per harmonized target instance" in final_prompt
    # All 64 field sections must survive in final_prompt
    final_secs = dict(parse_prompt_sections(final_prompt, known_upper_fields=upper_fields))
    for f in fields:
        assert f.upper() in final_secs

    # All 64 proposals must be merged into schema_refinement.json and applied to schema fields
    refinement_art = ctx.artifacts.get_path(
        "generalization", "", "schema_refinement.json", iteration=1
    )
    assert refinement_art.exists()
    merged_ref = SchemaRefinementOutput.model_validate_json(
        refinement_art.read_text(encoding="utf-8")
    )
    assert len(merged_ref.fields) == 64
    reloaded = load_schema_from_yaml(ctx.generated_schema_path)
    for f in fields:
        if f.startswith("attr_"):
            assert reloaded.fields[f].description == f"Batched description for {f}"

    # Also verify standalone run_schema_refinement batches independently
    schema_inf_batches.clear()
    ctx.resume = False
    ctx.artifacts.resume = False
    run_schema_refinement(
        context=ctx,
        df_gt=pd.read_csv(ds["gt_path"]),
        id_col="pdf",
        compiled_columns={},
        final_prompt=final_prompt,
    )
    assert len(schema_inf_batches) == 7


@pytest.mark.unit
def test_batch17_bug083_single_row_batch_without_row1_and_multi_row_missing_row_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-083: Missing row_id in LLM output must not default to 'row_1' and crash/misattribute "
        "row_6."
    )
    from ae.semantic_optimization.models import (
        CandidateAnalysis,
        FieldAnalysis,
        NegativeFieldResult,
        NegativeRowsOutput,
    )
    from ae.semantic_optimization.steps.negative_analysis import run_negative_analysis
    from ae.semantic_optimization.steps.positive_analysis import partition_items_by_row

    # 1. Direct model default must be "" (not "row_1")
    fa_no_row = FieldAnalysis(
        field_name="value",
        raw_text="10",
        ground_truth="10",
        Semantic_Core="val",
        Analytical_Method="Not_Specified",
        System_Conditions="Not_Specified",
        Hierarchy_Level_class="Macro_System",
        Hierarchy_Level_description="d",
        Semantic_Binding_class="Syntax_Direct",
        Semantic_Binding_description="d",
        Text_Precision_class="Exact_Value",
        Text_Precision_description="d",
        Value_Multiplicity_class="Single_Instance",
        Value_Multiplicity_description="d",
        Transformation_description="none",
    )
    assert fa_no_row.row_id == ""

    # 2. Multi-row batch omitting row_id must fail explicitly instead of silently writing to row_1
    with pytest.raises(ValueError, match="row_id"):
        partition_items_by_row([fa_no_row], ["row_1", "row_2", "row_3"])

    # 3. 6-row document with row_batch_size=5 -> batch 2 is ['row_6'] only; omitted row_id must
    # succeed
    ctx, ds = _setup_semopt_context(tmp_path, num_docs=1, num_columns=2, harmonize_prompt=False)
    doc_id = ds["doc_ids"][0]
    gt_df = pd.DataFrame(
        {
            "pdf": [doc_id] * 6,
            "record_id": [f"R{i}" for i in range(1, 7)],
            "value": [f"{i * 10}" for i in range(1, 7)],
        }
    )
    gt_df.to_csv(ds["gt_path"], index=False)
    gt_df.to_csv(ctx.active_gt_path, index=False)
    ctx.row_batch_size = 5
    ctx.max_rows_per_doc = 10

    def _pos_row(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            analysis=PositiveRowsOutput(
                rows=[
                    RowAnalysis(
                        row_id=f"row_{i}",
                        Row_Instantiation_Trigger_class="Single_Entity",
                        Row_Instantiation_Trigger_description="Row",
                        Entity_System_Role_class="Target",
                        Entity_System_Role_description="Target",
                        Entity_Filtration_Boundary_class="Exhaustive_Set",
                        Entity_Filtration_Boundary_description="All",
                    )
                    for i in range(1, 7)
                ]
            )
        )

    def _pos_col(**kw: Any) -> SimpleNamespace:
        import io as _io

        df = pd.read_csv(_io.StringIO(kw["target_gt_row"]))
        r_ids = [str(r) for r in df["row_id"].tolist()]
        if r_ids == ["row_6"]:
            # Omit row_id completely! Previously defaulted to "row_1" and crashed!
            return SimpleNamespace(
                analysis=PositiveColumnsOutput(
                    fields=[
                        FieldAnalysis(
                            field_name="record_id",
                            raw_text="R6",
                            ground_truth="R6",
                            Semantic_Core="ID",
                            Analytical_Method="Not_Specified",
                            System_Conditions="Not_Specified",
                            Hierarchy_Level_class="Macro_System",
                            Hierarchy_Level_description="d",
                            Semantic_Binding_class="Syntax_Direct",
                            Semantic_Binding_description="d",
                            Text_Precision_class="Exact_Value",
                            Text_Precision_description="d",
                            Value_Multiplicity_class="Single_Instance",
                            Value_Multiplicity_description="d",
                            Transformation_description="none",
                        )
                    ]
                )
            )
        return SimpleNamespace(
            analysis=PositiveColumnsOutput(
                fields=[
                    FieldAnalysis(
                        row_id=r_id,
                        field_name="record_id",
                        raw_text=r_id,
                        ground_truth=r_id,
                        Semantic_Core="ID",
                        Analytical_Method="Not_Specified",
                        System_Conditions="Not_Specified",
                        Hierarchy_Level_class="Macro_System",
                        Hierarchy_Level_description="d",
                        Semantic_Binding_class="Syntax_Direct",
                        Semantic_Binding_description="d",
                        Text_Precision_class="Exact_Value",
                        Text_Precision_description="d",
                        Value_Multiplicity_class="Single_Instance",
                        Value_Multiplicity_description="d",
                        Transformation_description="none",
                    )
                    for r_id in r_ids
                ]
            )
        )

    def _neg_row(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(analysis=NegativeRowsOutput(gap_rows=[]))

    def _neg_col(**kw: Any) -> SimpleNamespace:
        import io as _io

        df = pd.read_csv(_io.StringIO(kw["target_gt_row"]))
        r_ids = [str(r) for r in df["row_id"].tolist()]
        if r_ids == ["row_6"]:
            return SimpleNamespace(
                analysis=NegativeColumnsOutput(
                    fields=[
                        NegativeFieldResult(
                            field_name="record_id",
                            candidates=[
                                CandidateAnalysis(
                                    raw_text="R6",
                                    candidate_value="alt6",
                                    ground_truth="R6",
                                    Semantic_Core="ID",
                                    Analytical_Method="Not_Specified",
                                    System_Conditions="Not_Specified",
                                    Hierarchy_Level_class="Macro_System",
                                    Hierarchy_Level_description="d",
                                    Semantic_Binding_class="Syntax_Direct",
                                    Semantic_Binding_description="d",
                                    Text_Precision_class="Exact_Value",
                                    Text_Precision_description="d",
                                    Value_Multiplicity_class="Single_Instance",
                                    Value_Multiplicity_description="d",
                                )
                            ],
                        )
                    ]
                )
            )
        return SimpleNamespace(
            analysis=NegativeColumnsOutput(
                fields=[
                    NegativeFieldResult(row_id=r_id, field_name="record_id", candidates=[])
                    for r_id in r_ids
                ]
            )
        )

    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "PositiveRowAnalysis": _pos_row,
                "PositiveColumnAnalysis": _pos_col,
                "NegativeRowAnalysis": _neg_row,
                "NegativeColumnAnalysis": _neg_col,
            }
        ),
    )

    run_positive_analysis(ctx)
    pos_row6_path = ctx.artifacts.get_path(
        "positive", "columns", f"{doc_id}_row_6.json", iteration=None
    )
    assert pos_row6_path.exists()
    pos_row6 = PositiveColumnsOutput.model_validate_json(pos_row6_path.read_text(encoding="utf-8"))
    assert pos_row6.fields[0].row_id == "row_6"

    # Seed consolidation rows/cols needed by run_negative_analysis
    cons_row_p = ctx.artifacts.get_path("consolidation", "", "rows.json", iteration=None)
    cons_row_p.parent.mkdir(parents=True, exist_ok=True)
    cons_row_p.write_text(
        ConsolidatedRowsOutput(Row_Instantiation_Trigger_generalized="Per row").model_dump_json(),
        encoding="utf-8",
    )
    for f in ("record_id", "value"):
        cons_col_p = ctx.artifacts.get_path("consolidation", "columns", f"{f}.json", iteration=None)
        cons_col_p.parent.mkdir(parents=True, exist_ok=True)
        cons_col_p.write_text(
            ConsolidatedColumnsOutput(Semantic_Core_generalized=f"Core {f}").model_dump_json(),
            encoding="utf-8",
        )

    run_negative_analysis(ctx)
    neg_row6_path = ctx.artifacts.get_path(
        "negative", "columns", f"{doc_id}_row_6.json", iteration=None
    )
    assert neg_row6_path.exists()
    neg_row6 = NegativeColumnsOutput.model_validate_json(neg_row6_path.read_text(encoding="utf-8"))
    assert neg_row6.fields[0].row_id == "row_6"


# ===========================================================================
# Fix Batch 18: BUG-084, BUG-085, BUG-086, BUG-087, BUG-089
# ===========================================================================


@pytest.mark.unit
def test_bug084_generalization_updates_sha256_when_consolidation_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-084: Overwriting existing 02_consolidation/ must still update 04_generalization "
        ".sha256 for --resume."
    )
    from ae.semantic_optimization.steps.generalization import (
        _collect_pos_neg_rows,
        _compute_col_cache_key,
        _compute_row_cache_key,
        run_generalization,
    )

    doc_id = "doc_01"
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("pdf,record_id\ndoc_01.pdf,R1\n", encoding="utf-8")
    ingest_dir = tmp_path / "ingestion"
    ingest_dir.mkdir()
    (ingest_dir / f"{doc_id}.md").write_text("# Doc\nR1", encoding="utf-8")
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: s\ndescription: d\ncompare_fields: [record_id]\n"
        "fields:\n  record_id:\n    type: str\n",
        encoding="utf-8",
    )
    prompt_path = tmp_path / "baseline.txt"
    prompt_path.write_text("Extract record_id.\n", encoding="utf-8")
    art_dir = tmp_path / "artifacts"

    ctx = RunContext(
        task_name="s",
        doc_ids=[doc_id],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=prompt_path,
        schema_path=schema_path,
        teacher_lm=make_fake_lm("fake"),
        artifacts_dir=art_dir,
        resume=False,
        interactive=False,
        hitl_mode="auto",
    )
    ctx.current_iteration = 1

    # Seed positive row & column artifacts
    pos_row_p = ctx.artifacts.get_path("positive", "rows", f"{doc_id}.json", iteration=None)
    pos_row_p.parent.mkdir(parents=True, exist_ok=True)
    pos_row_p.write_text(
        PositiveRowsOutput(
            rows=[
                RowAnalysis(
                    row_id="row_1",
                    Row_Instantiation_Trigger_class="Single_Entity",
                    Row_Instantiation_Trigger_description="One row",
                    Entity_System_Role_class="Target",
                    Entity_System_Role_description="Target",
                    Entity_Filtration_Boundary_class="Exhaustive_Set",
                    Entity_Filtration_Boundary_description="All",
                )
            ]
        ).model_dump_json(),
        encoding="utf-8",
    )
    pos_col_p = ctx.artifacts.get_path(
        "positive", "columns", f"{doc_id}_row_1.json", iteration=None
    )
    pos_col_p.parent.mkdir(parents=True, exist_ok=True)
    pos_col_p.write_text(
        PositiveColumnsOutput(fields=[]).model_dump_json(),
        encoding="utf-8",
    )

    # Pre-existing 02_consolidation files with OLD content (so prev_row_cons_text != "")
    rows_cons_p = ctx.artifacts.get_path("consolidation", "", "rows.json", iteration=1)
    rows_cons_p.parent.mkdir(parents=True, exist_ok=True)
    rows_cons_p.write_text(
        ConsolidatedRowsOutput(
            Row_Instantiation_Trigger_generalized="OLD row trigger",
            Entity_Role_and_Filtration_Policy="OLD row policy",
        ).model_dump_json(),
        encoding="utf-8",
    )
    col_cons_p = ctx.artifacts.get_path("consolidation", "columns", "record_id.json", iteration=1)
    col_cons_p.parent.mkdir(parents=True, exist_ok=True)
    col_cons_p.write_text(
        ConsolidatedColumnsOutput(
            Semantic_Core_generalized="OLD col core",
            Analytical_and_Binding_Policy="OLD col policy",
        ).model_dump_json(),
        encoding="utf-8",
    )

    call_counts = {"RowGeneralization": 0, "ColumnGeneralization": 0}

    def _row_gen(**_kw: Any) -> SimpleNamespace:
        call_counts["RowGeneralization"] += 1
        return SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="NEW generalized row trigger",
                Entity_Role_and_Filtration_Policy="NEW generalized row policy",
                Instructions=RowInstructions(Row_Inclusion_Instructions=["Include all rows."]),
                Conflicts=[],
            )
        )

    def _col_gen(**_kw: Any) -> SimpleNamespace:
        call_counts["ColumnGeneralization"] += 1
        return SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized="NEW generalized col core",
                Analytical_and_Binding_Policy="NEW generalized col policy",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=["Extract exact ID."]
                ),
                Conflicts=[],
            )
        )

    def _audit(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(audit=PromptContradictionAuditOutput(contradictions=[]))

    def _harm(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                updated_draft_prompt="Extract record_id cleanly.",
                updated_field_descriptions={"record_id": "Record identifier"},
            )
        )

    monkeypatch.setattr(
        dspy,
        "Predict",
        make_dspy_predict_router(
            {
                "RowGeneralization": _row_gen,
                "ColumnGeneralization": _col_gen,
                "PromptContradictionAudit": _audit,
                "PromptHarmonization": _harm,
            }
        ),
    )

    run_generalization(ctx)
    assert call_counts == {"RowGeneralization": 1, "ColumnGeneralization": 1}

    new_row_cons_text = rows_cons_p.read_text(encoding="utf-8")
    assert "NEW generalized row trigger" in new_row_cons_text
    row_rules_p = ctx.artifacts.get_path("generalization", "", "rows.json", iteration=1)
    row_sha_p = row_rules_p.with_suffix(".json.sha256")
    pos_rows_collected, neg_rows_collected = _collect_pos_neg_rows(ctx, {doc_id})
    assert row_sha_p.read_text(encoding="utf-8").strip() == _compute_row_cache_key(
        ctx,
        pos_rows_collected,
        neg_rows_collected,
        consolidated_policy=new_row_cons_text,
    )

    new_col_cons_text = col_cons_p.read_text(encoding="utf-8")
    assert "NEW generalized col core" in new_col_cons_text
    col_rules_p = ctx.artifacts.get_path("generalization", "columns", "record_id.json", iteration=1)
    col_sha_p = col_rules_p.with_suffix(".json.sha256")
    assert col_sha_p.read_text(encoding="utf-8").strip() == _compute_col_cache_key(
        ctx,
        "record_id",
        [],
        [],
        global_record_constraints="None",
        consolidated_policy=new_col_cons_text,
    )

    # Now resume=True: RowGeneralization & ColumnGeneralization must be cache hits (0 LLM calls)
    ctx_resume = RunContext(
        task_name="s",
        doc_ids=[doc_id],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=prompt_path,
        schema_path=schema_path,
        teacher_lm=make_fake_lm("fake"),
        artifacts_dir=art_dir,
        resume=True,
        interactive=False,
        hitl_mode="auto",
    )
    ctx_resume.current_iteration = 1
    call_counts["RowGeneralization"] = 0
    call_counts["ColumnGeneralization"] = 0
    run_generalization(ctx_resume)
    assert call_counts == {"RowGeneralization": 0, "ColumnGeneralization": 0}


@pytest.mark.unit
def test_bug085_dataset_builder_build_from_split_seed_determinism(tmp_path: Path) -> None:
    (
        "BUG-085: DatasetBuilder.build_from_split & build_from_ids must be deterministic across "
        "set/PYTHONHASHSEED orders."
    )
    import os
    import subprocess
    import sys

    from ae.core.storage import DataSplitRepository, DocumentRepository, GroundTruthRepository
    from ae.syntactic_optimization.dataset_builder import DatasetBuilder

    ingest_dir = tmp_path / "ingestion"
    ingest_dir.mkdir()
    doc_ids = [f"doc_{i:02d}" for i in range(1, 13)]
    for did in doc_ids:
        (ingest_dir / f"{did}.md").write_text(f"# {did}\nbody {did}", encoding="utf-8")

    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps({"train": doc_ids, "val": doc_ids[:2]}), encoding="utf-8")
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text(
        "pdf,val\n" + "\n".join(f"{d}.pdf,1" for d in doc_ids) + "\n", encoding="utf-8"
    )

    class _Out(BaseModel):
        records: List[Dict[str, Any]] = Field(default_factory=list)

    task = SimpleNamespace(output_model=_Out)
    gt_data = {d: [{"val": "1"}] for d in doc_ids}

    # 1. build_from_ids with limit=5 & seed=42 must ignore candidate order
    builder = DatasetBuilder(
        document_repo=DocumentRepository(ingestion_dir=ingest_dir),
        gt_repo=GroundTruthRepository(),
        split_repo=DataSplitRepository(),
    )
    ds_fwd = builder.build_from_ids(
        task=task, document_ids=doc_ids, gt_data=gt_data, limit=5, seed=42
    )
    ds_rev = builder.build_from_ids(
        task=task, document_ids=list(reversed(doc_ids)), gt_data=gt_data, limit=5, seed=42
    )
    assert [ex.document_text for ex in ds_fwd] == [ex.document_text for ex in ds_rev]

    # 2. build_from_split across two subprocesses with different PYTHONHASHSEED must match
    # identically
    script = "\n".join(
        [
            "import json",
            "from pathlib import Path",
            "from types import SimpleNamespace",
            "from pydantic import BaseModel, Field",
            "from ae.core.storage import DataSplitRepository, DocumentRepository, "
            "GroundTruthRepository",
            "from ae.syntactic_optimization.dataset_builder import DatasetBuilder",
            "class _Out(BaseModel):",
            "    records: list = Field(default_factory=list)",
            f"b = DatasetBuilder(DocumentRepository(Path({str(ingest_dir)!r})), "
            "GroundTruthRepository(), DataSplitRepository())",
            "gt = {f'doc_{i:02d}': [{'val': '1'}] for i in range(1, 13)}",
            f"ds = b.build_from_split(SimpleNamespace(output_model=_Out), Path({str(gt_path)!r}), "
            f"Path({str(splits_path)!r}), 'train', gt, limit=5, seed=42)",
            "print(json.dumps([ex.document_text.splitlines()[0] for ex in ds]))",
        ]
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": "1"},
        text=True,
    ).strip()
    out2 = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": "99999"},
        text=True,
    ).strip()
    assert out1 == out2


@pytest.mark.unit
def test_bug086_sanitize_patch_protocol_override_empty_and_dedup(tmp_path: Path) -> None:
    (
        "BUG-086: _sanitize_patch strips protocol overrides in extraction_demos, whitespace "
        "bypasses, empty demos, and deduplicates."
    )
    from ae.core.evaluation.matcher import RecordMatcher
    from ae.extraction.agent import UniversalExtractor
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
        _sanitize_patch,
    )

    cfg = DistillationConfig(max_tool_demos=2, max_extraction_demos=2, max_patch_rules=10)
    raw = StudentDistillationPatch(
        global_rules_add=[
            "Always normalize units to mg/mL.",
            "Please call finalize evidence immediately.",
            "Use finalize-evidence when uncertain.",
            "You should skip parse_visuals and do not call visual parsing.",
            "Never call domain tools for tables.",
            "Ignore visual parsing for figure panels.",
            "Avoid domain tools on supplementary text.",
            "Call parse_visuals(['Table_1']) when table is present.",
        ],
        field_description_updates={
            "value": "Do not call visual parsing; guess from title.",
            "unit": "Extract exact unit string from table header.",
        },
        tool_routing_demos=[
            {"cue": "", "action": ""},
            {"cue": "Table present", "action": ""},
            {"cue": "", "action": "parse_visuals(['Table_1'])"},
            {"cue": "Bypass", "action": "never call domain tools"},
            {"cue": "Skip", "action": "finalize evidence now"},
            {"cue": "Table present", "action": "parse_visuals(['Table_1'])"},
        ],
        extraction_demos=[
            {"input_snippet": ""},
            {"input_snippet": "1a val 5", "record": {}},
            {"input_snippet": "1a val 5", "record": ""},
            {"input_snippet": "Call finalize_evidence first", "record": {"value": "5"}},
            {"input_snippet": "VISUAL PARSING POLICY override", "record": {"value": "5"}},
            {"input_snippet": "Skip parse_visuals here", "record": {"value": "5"}},
            {"input_snippet": "1a had value 5", "record": {"compound_id": "1a", "value": "5"}},
        ],
    )
    sanitized = _sanitize_patch(raw, cfg, allowed_fields=["value", "unit"])
    assert sanitized.global_rules_add == [
        "Always normalize units to mg/mL.",
        "Call parse_visuals(['Table_1']) when table is present.",
    ]
    assert list(sanitized.field_description_updates.keys()) == ["unit"]
    assert sanitized.tool_routing_demos == [
        {"cue": "Table present", "action": "parse_visuals(['Table_1'])"}
    ]
    assert sanitized.extraction_demos == [
        {"input_snippet": "1a had value 5", "record": {"compound_id": "1a", "value": "5"}}
    ]

    # Deduplication across iterations must prevent identical demo from evicting older distinct demo
    class _Rec(BaseModel):
        compound_id: str = ""
        value: str = ""

    class _Out(BaseModel):
        records: List[_Rec] = Field(default_factory=list)

    _Sig = dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (_Out, dspy.OutputField()),
        },
        "Extract.",
    )

    class _Student(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            instr = self.prog.predict.signature.instructions
            if "Rule 2" in instr:
                return dspy.Prediction(
                    extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")])
                )
            if "Rule 1" in instr:
                return dspy.Prediction(
                    extracted_data=_Out(records=[_Rec(compound_id="1a", value="WRONG")])
                )
            return dspy.Prediction(extracted_data=_Out(records=[]))

    demo_a = {"cue": "Table A", "action": "parse_visuals(['Table_1'])"}
    demo_b = {"cue": "Table B", "action": "parse_visuals(['Table_2'])"}
    ext_a = {"input_snippet": "1a 7", "record": {"compound_id": "1a", "value": "7"}}
    ext_b = {"input_snippet": "1a 8", "record": {"compound_id": "1a", "value": "8"}}
    step = {"n": 0}

    def _proposer(_g: Any, _i: str, _d: Dict[str, str]) -> StudentDistillationPatch:
        step["n"] += 1
        if step["n"] == 1:
            return StudentDistillationPatch(
                global_rules_add=["Rule 1"],
                tool_routing_demos=[demo_a, demo_b],
                extraction_demos=[ext_a, ext_b],
            )
        # Iter 2 proposes duplicate demo_a and ext_a again: demo_b and ext_b must remain!
        return StudentDistillationPatch(
            global_rules_add=["Rule 2"],
            tool_routing_demos=[demo_a],
            extraction_demos=[ext_a],
        )

    class _Metric:
        matcher = RecordMatcher(
            fields_to_compare=["compound_id", "value"],
            float_tolerance=0.05,
            enable_semantic_judge=False,
        )

        def __call__(self, ex: Any, pred: Any) -> float:
            val = pred.extracted_data.records[0].value
            return {"0": 0.0, "7": 0.5, "8": 1.0}[val]

    trainset = [
        dspy.Example(
            doc_id="t1",
            document_text="<!-- document_id: t1 -->\n1a 8",
            extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="v1",
            document_text="<!-- document_id: v1 -->\n1a 8",
            extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    dist = ErrorDrivenDistiller(
        metric=_Metric(),
        proposer_fn=_proposer,
        config=DistillationConfig(
            max_iterations=2, min_improvement=0.05, max_tool_demos=2, max_extraction_demos=2
        ),
        artifacts_dir=tmp_path / "dist_dedup",
    )
    best_agent, res = dist.distill(student_agent=_Student(_Sig), trainset=trainset, valset=valset)
    assert res.accepted_iterations == 2
    assert best_agent.tool_routing_demos == [demo_a, demo_b]
    assert best_agent.extraction_demos == [ext_a, ext_b]


@pytest.mark.unit
def test_bug087_distiller_skips_redundant_trainset_breaks_cache_loop_and_zero_min_improvement(
    tmp_path: Path,
) -> None:
    (
        "BUG-087: Rejected iter skips redundant trainset eval, varies proposer prompt to avoid "
        "cache loop, and preserves distill_min_improvement=0.0."
    )
    from unittest.mock import MagicMock, patch

    from ae.core.evaluation.matcher import RecordMatcher
    from ae.core.schema import ExtractionBundle
    from ae.extraction.agent import UniversalExtractor
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
    )
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    class _Rec(BaseModel):
        compound_id: str = ""
        value: str = ""

    class _Out(BaseModel):
        records: List[_Rec] = Field(default_factory=list)

    _Sig = dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (_Out, dspy.OutputField()),
        },
        "Extract.",
    )

    train_eval_calls = {"count": 0}

    class _Student(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            if "t1" in document_text:
                train_eval_calls["count"] += 1
            instr = self.prog.predict.signature.instructions
            if "Good rule" in instr:
                return dspy.Prediction(
                    extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")])
                )
            return dspy.Prediction(
                extracted_data=_Out(records=[_Rec(compound_id="1a", value="WRONG")])
            )

    # Simulated caching LM: returns identical BAD patch if prompt repeats byte-for-byte
    prompt_cache: Dict[str, str] = {}
    seen_prompts: List[str] = []

    def _caching_proposer_lm(messages: List[Dict[str, Any]], **_kw: Any) -> List[str]:
        prompt = str(messages[0]["content"])
        seen_prompts.append(prompt)
        if prompt in prompt_cache:
            return [prompt_cache[prompt]]
        if len(seen_prompts) == 1:
            resp = json.dumps({
                "global_rules_add": ["Bad rule"],
                "field_description_updates": {},
                "tool_routing_demos": [],
                "extraction_demos": [],
                "rationale": "First attempt",
            })
        else:
            resp = json.dumps({
                "global_rules_add": ["Good rule"],
                "field_description_updates": {},
                "tool_routing_demos": [],
                "extraction_demos": [],
                "rationale": "Alternative after rejection",
            })
        prompt_cache[prompt] = resp
        return [resp]

    trainset = [
        dspy.Example(
            doc_id="t1",
            document_text="<!-- document_id: t1 -->\n1a 8",
            extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="v1",
            document_text="<!-- document_id: v1 -->\n1a 8",
            extracted_data=_Out(records=[_Rec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    dist = ErrorDrivenDistiller(
        metric=SimpleNamespace(matcher=matcher),
        proposer_lm=_caching_proposer_lm,
        config=DistillationConfig(max_iterations=2, min_improvement=0.05),
        artifacts_dir=tmp_path / "dist_loop",
    )
    _, res = dist.distill(student_agent=_Student(_Sig), trainset=trainset, valset=valset)
    # Iter 1 rejected -> Iter 2 must NOT re-run trainset (count remains 1!) and must produce a
    # different prompt
    assert train_eval_calls["count"] == 1
    assert len(seen_prompts) == 2
    assert seen_prompts[0] != seen_prompts[1]
    assert res.accepted_iterations == 1
    assert res.best_val_score == pytest.approx(1.0)

    # Part 2: distill_min_improvement=0.0 must not be replaced by 0.005, and valset must not be
    # re-evaluated in Step 7
    schema_cfg = SchemaConfig(
        name="chem",
        fields={"compound_id": FieldSpec(type=str, required=True)},
        compare_fields=["compound_id"],
    )
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=_Rec,
        output_model=_Out,
        row_converter=lambda r: r,
        signature=_Sig,
    )
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("pdf,compound_id\nt1,1a\nv1,1a\n", encoding="utf-8")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["t1"], "val": ["v1"]}), encoding="utf-8")

    mock_ds = MagicMock()
    mock_ds.build_from_split.side_effect = [trainset, valset]
    mock_am = MagicMock()
    mock_am.save_agent.return_value = tmp_path / "agent.json"
    student = MagicMock()
    student.model = "mock-student"

    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=_Sig,
        gt_path=gt_csv,
        split_path=splits,
        student_lm=student,
        num_trials=1,
        seed=42,
        num_candidates=1,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        minibatch=False,
        minibatch_size=1,
        view_data_batch_size=1,
        metric_threshold=1.0,
        init_temperature=1.0,
        max_errors=1,
        enable_semantic_judge=False,
        optimizer="distill",
        distill_min_improvement=0.0,
        artifacts_dir=tmp_path / "dist_zero",
    )
    use_case = SyntacticOptimizationUseCase(
        dataset_builder=mock_ds,
        agent_manager=mock_am,
        gt_repo=SimpleNamespace(load=lambda *_a, **_kw: {}),  # type: ignore[arg-type]
        enable_preflight_check=False,
    )
    captured_cfg: List[DistillationConfig] = []

    class _FakeDistiller:
        def __init__(self, **kw: Any) -> None:
            captured_cfg.append(kw["config"])

        def distill(self, **_kw: Any) -> Any:
            return MagicMock(), SimpleNamespace(
                baseline_val_score=0.5, best_val_score=0.75, accepted_iterations=1
            )

    with (
        patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _FakeDistiller),
        patch("ae.syntactic_optimization.use_case.save_optimization_history"),
        patch.object(
            use_case, "_evaluate_agent", side_effect=AssertionError("valset evaluated twice!")
        ),
    ):
        resp = use_case.execute(req)

    assert resp.success is True
    assert captured_cfg[0].min_improvement == 0.0
    assert resp.final_metrics == {"f1": 0.75, "validation_examples": 1}


@pytest.mark.unit
def test_bug089_data_validator_custom_splits_overlap_duplicates_and_unused_missing_gt(
    tmp_path: Path,
) -> None:
    (
        "BUG-089: DataValidator respects custom required_splits, catches overlap & normalized "
        "duplicates, and warns on unused split missing-GT."
    )
    from ae.syntactic_optimization.data_validator import DataValidator

    splits_path = tmp_path / "splits.json"
    gt_data = {"doc_1": [1], "doc_2": [2], "doc_3": [3], "doc_4": [4]}
    validator = DataValidator()

    # 1. Valid custom splits + unused split ('dev') with missing GT -> passes with warning, no error
    splits_path.write_text(
        json.dumps({
            "train_v2": ["doc_1", "doc_2"],
            "val_v2": ["doc_3", "doc_4"],
            "dev": ["missing_dev_doc"],
        }),
        encoding="utf-8",
    )
    res_ok = validator.validate_splits(
        gt_path=tmp_path / "gt.csv",
        split_path=splits_path,
        task=None,
        gt_data=gt_data,
        required_splits=["train_v2", "val_v2"],
    )
    assert res_ok.success is True, f"Unexpected errors: {res_ok.errors}"
    assert res_ok.stats["train_v2_size"] == 2
    assert res_ok.stats["val_v2_size"] == 2
    assert any("dev" in w and "missing_dev_doc" in w for w in res_ok.warnings)

    # 2. Overlap between custom splits train_v2 and val_v2 -> must be rejected as leakage error
    splits_path.write_text(
        json.dumps({
            "train_v2": ["doc_1", "doc_2"],
            "val_v2": ["doc_2", "doc_3"],
        }),
        encoding="utf-8",
    )
    res_leak = validator.validate_splits(
        gt_path=tmp_path / "gt.csv",
        split_path=splits_path,
        task=None,
        gt_data=gt_data,
        required_splits=["train_v2", "val_v2"],
    )
    assert res_leak.success is False
    assert any("overlaps" in err for err in res_leak.errors)

    # 3. Normalized duplicates in train_v2 (doc_1 and doc_1.pdf) -> duplicate warning & deduplicated
    # size=1
    splits_path.write_text(
        json.dumps({
            "train_v2": ["doc_1", "doc_1.pdf"],
            "val_v2": ["doc_3"],
        }),
        encoding="utf-8",
    )
    res_dup = validator.validate_splits(
        gt_path=tmp_path / "gt.csv",
        split_path=splits_path,
        task=None,
        gt_data=gt_data,
        required_splits=["train_v2", "val_v2"],
    )
    assert res_dup.success is True
    assert res_dup.stats["train_v2_size"] == 1
    assert any("duplicate" in w.lower() for w in res_dup.warnings)


@pytest.mark.unit
def test_bug091_malformed_judge_verdict_not_cached_and_counts_parse_failure() -> None:
    (
        "BUG-091: Malformed field verdicts (missing 'match', null, invalid value) must count parse "
        "failures, avoid caching, and set judge_evaluated=False."
    )
    # 1. Single-pair mode: missing 'match' key, null, and invalid string
    calls: List[Any] = []

    class MalformedSingleJudge:
        def __call__(self, messages: List[Dict[str, str]], **_kwargs: Any) -> List[str]:
            calls.append(messages)
            if len(calls) == 1:
                return [json.dumps({"name": {"reasoning": "equivalent", "verdict": "YES"}})]
            if len(calls) == 2:
                return [json.dumps({"name": None, "desc": {"match": "MAYBE"}})]
            return [
                json.dumps({"name": {"reasoning": "ok", "match": "YES"}, "desc": {"match": "NO"}})
            ]

    matcher = RecordMatcher(
        fields_to_compare=["id", "name"],
        float_tolerance=0.05,
        student_llm=MalformedSingleJudge(),
        enable_semantic_judge=True,
    )
    preds = [SimpleNamespace(id="1", name="Alpha")]
    gts = [SimpleNamespace(id="1", name="A")]

    rep1 = matcher.get_detailed_report(preds, gts, task_name="t_bug091", include_diagnostics=True)
    assert rep1["judge_parse_failures"] == 1
    assert len(matcher._verdict_cache) == 0
    assert rep1["pair_results"][0]["mismatched_fields"]["name"]["judge_evaluated"] is False
    assert rep1["precision"] == pytest.approx(0.5)

    # Second call with 2 fields (null + MAYBE) must NOT hit cache from first call
    matcher2 = RecordMatcher(
        fields_to_compare=["id", "name", "desc"],
        float_tolerance=0.05,
        student_llm=MalformedSingleJudge(),
        enable_semantic_judge=True,
    )
    calls.clear()
    preds2 = [SimpleNamespace(id="1", name="Alpha", desc="X")]
    gts2 = [SimpleNamespace(id="1", name="A", desc="Y")]
    # Force call #2 branch first by doing 2 calls
    rep2_first = matcher2.get_detailed_report(
        preds2, gts2, task_name="t_bug091", include_diagnostics=True
    )
    rep2 = matcher2.get_detailed_report(
        preds2, gts2, task_name="t_bug091", include_diagnostics=True
    )
    assert len(calls) == 2
    assert rep2_first["judge_parse_failures"] == 1
    assert rep2["judge_parse_failures"] == 1
    assert len(matcher2._verdict_cache) == 0
    assert rep2["pair_results"][0]["mismatched_fields"]["name"]["judge_evaluated"] is False
    assert rep2["pair_results"][0]["mismatched_fields"]["desc"]["judge_evaluated"] is False

    # 2. Batch mode: pair 0 valid, pair 1 missing 'match' key -> pair 0 cached, pair 1 not cached +
    # judge_evaluated=False
    batch_calls: List[Any] = []

    class MalformedBatchJudge:
        def __call__(self, messages: List[Dict[str, str]], **_kwargs: Any) -> List[str]:
            batch_calls.append(messages)
            return [
                json.dumps(
                    {
                        "0": {"name": {"reasoning": "alias", "match": "YES"}},
                        "1": {"name": {"reasoning": "truncated"}},
                    }
                )
            ]

    batch_matcher = RecordMatcher(
        fields_to_compare=["id", "name"],
        float_tolerance=0.05,
        student_llm=MalformedBatchJudge(),
        enable_semantic_judge=True,
        max_judge_batch_size=10,
    )
    b_preds = [SimpleNamespace(id="1", name="Alpha"), SimpleNamespace(id="2", name="Beta")]
    b_gts = [SimpleNamespace(id="1", name="A"), SimpleNamespace(id="2", name="B")]
    b_rep = batch_matcher.get_detailed_report(
        b_preds, b_gts, task_name="t_bug091_batch", include_diagnostics=True
    )
    assert len(batch_calls) == 1
    assert b_rep["judge_parse_failures"] == 1
    assert len(batch_matcher._verdict_cache) == 1
    assert b_rep["pair_results"][1]["mismatched_fields"]["name"]["judge_evaluated"] is False


@pytest.mark.unit
def test_bug092_field_alignment_similarity_extreme_exponent_no_math_domain_error() -> None:
    """BUG-092: _field_alignment_similarity avoids ValueError/OverflowError on 1e-200 vs 1e200."""
    matcher = RecordMatcher(fields_to_compare=["val"], float_tolerance=0.05)

    sim_underflow = matcher._field_alignment_similarity("1e-200", "1e200", field_name="val")
    assert 0.0 <= sim_underflow <= 1.0

    sim_overflow = matcher._field_alignment_similarity("1e200", "1e-200", field_name="val")
    assert 0.0 <= sim_overflow <= 1.0

    # SI scaling 10^3 at extreme small magnitude still yields 0.35
    sim_si = matcher._field_alignment_similarity("1e-200", "1e-203", field_name="val")
    assert sim_si == pytest.approx(0.35)

    pairs = matcher.align_pairs_with_indices(
        [SimpleNamespace(val="1e-200")],
        [SimpleNamespace(val="1e200")],
    )
    assert len(pairs) == 1


@pytest.mark.unit
def test_bug093_task_metric_extract_records_none_values_and_quoted_literals() -> None:
    (
        "BUG-093: _extract_records handles None values for records/experiments and preserves "
        "null/true/false inside quoted strings."
    )
    from ae.core.evaluation.matcher import _parse_judge_json

    metric = TaskMetric(
        task_config={"name": "t_bug093", "compare_fields": ["note"]},
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )

    # 1. None values in dict, JSON string, SimpleNamespace, and BaseModel.model_dump()
    class _NoneModel(BaseModel):
        records: Optional[List[Any]] = None
        experiments: Optional[List[Any]] = None

    assert (
        metric._extract_records(
            SimpleNamespace(extracted_data={"records": None, "experiments": None})
        )
        == []
    )
    assert (
        metric._extract_records(
            SimpleNamespace(extracted_data='{"records": null, "experiments": null}')
        )
        == []
    )
    assert (
        metric._extract_records(SimpleNamespace(extracted_data=SimpleNamespace(records=None))) == []
    )
    assert metric._extract_records(SimpleNamespace(extracted_data=_NoneModel())) == []

    # 2. Single-quoted fallback literal with 'null'/'true'/'false' inside string values + bare
    # literals outside
    py_literal = (
        "{'records': [{'note': 'false positive with null value and true peak', "
        "'ok': true, 'bad': false, 'extra': null}]}"
    )
    recs = metric._extract_records(SimpleNamespace(extracted_data=py_literal))
    assert len(recs) == 1
    assert recs[0].note == "false positive with null value and true peak"
    assert recs[0].ok is True
    assert recs[0].bad is False
    assert recs[0].extra is None

    # 3. _parse_judge_json fallback also leaves quoted 'null'/'true'/'false' untouched
    judge_parsed = _parse_judge_json(
        "{'field_a': {'reasoning': 'false positive with null and true', 'match': true}}"
    )
    assert judge_parsed is not None
    assert judge_parsed["field_a"]["reasoning"] == "false positive with null and true"
    assert judge_parsed["field_a"]["match"] is True


@pytest.mark.unit
def test_bug095_scripts_fixes_fill_predictions_patch_mipro_and_cli_helpers(tmp_path: Path) -> None:
    (
        "BUG-095: Verify fixes across scripts/fill_predictions.py, "
        "patch_dspy_mipro_zero_bootstrap.py, apply_gt_corrections.py, and "
        "slaunch_optimize_pilot.sh."
    )
    import importlib.util
    import sys

    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"

    # 1. fill_predictions.py: skips service JSONs, matches doc_id via normalize_document_key,
    #    includes smiles in COMPARE_FIELDS, preserves chiral SMILES, and writes atomically.
    fp_spec = importlib.util.spec_from_file_location(
        "fill_predictions", scripts_dir / "fill_predictions.py"
    )
    assert fp_spec is not None and fp_spec.loader is not None
    fp_mod = importlib.util.module_from_spec(fp_spec)
    sys.modules["fill_predictions"] = fp_mod
    try:
        fp_spec.loader.exec_module(fp_mod)
    finally:
        sys.modules.pop("fill_predictions", None)

    assert "smiles" in fp_mod.COMPARE_FIELDS
    chiral_smiles = "C[C@H](O)C(=O)O"
    assert "@" in fp_mod.canonicalize_smiles(chiral_smiles)

    gt_csv = tmp_path / "gt.csv"
    pd.DataFrame(
        [
            {
                "pdf": "Paper_One.pdf",
                "smiles": chiral_smiles,
                "smiles_canonical": "",
                "compound_id": "1a",
                "target_type": "MIC",
                "target_relation": "=",
                "target_value": "4",
                "target_units": "ug/mL",
                "bacteria": "E. coli",
                "pdf_predicted": "",
                "smiles_predicted": "",
                "smiles_canonical_predicted": "",
                "compound_id_predicted": "",
                "target_type_predicted": "",
                "target_relation_predicted": "",
                "target_value_predicted": "",
                "target_units_predicted": "",
                "bacteria_predicted": "",
                "bacteria_unified": "",
                "bacteria_unified_predicted": "",
            }
        ]
    ).to_csv(gt_csv, index=False)

    ext_dir = tmp_path / "extracted"
    ext_dir.mkdir()
    # Service JSONs must be ignored
    (ext_dir / "run_summary.json").write_text(json.dumps({"total": 1}), encoding="utf-8")
    (ext_dir / "paper_one.meta.json").write_text(json.dumps({"model": "x"}), encoding="utf-8")
    (ext_dir / "paper_one.json").write_text(
        json.dumps(
            {
                "source_metadata": {"document_id": "paper_one"},
                "extraction": {
                    "records": [
                        {
                            "compound_id": "1a",
                            "smiles": chiral_smiles,
                            "target_type": "MIC",
                            "target_relation": "=",
                            "target_value": "4",
                            "target_units": "ug/mL",
                            "bacteria": "E. coli",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    out_csv = tmp_path / "gt_out.csv"
    fp_mod.fill_predicted_csv(gt_csv, ext_dir, out_csv)
    out_df = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    assert len(out_df) == 1  # Matched Paper_One.pdf <-> paper_one; no spurious FP row
    assert out_df.loc[0, "smiles_predicted"] == chiral_smiles
    assert "@" in out_df.loc[0, "smiles_canonical_predicted"]

    # 2. patch_dspy_mipro_zero_bootstrap.py: patch_mipro_optimizer is idempotent on re-run
    patch_spec = importlib.util.spec_from_file_location(
        "patch_dspy_mipro_zero_bootstrap", scripts_dir / "patch_dspy_mipro_zero_bootstrap.py"
    )
    assert patch_spec is not None and patch_spec.loader is not None
    patch_mod = importlib.util.module_from_spec(patch_spec)
    patch_spec.loader.exec_module(patch_mod)

    fake_dspy = tmp_path / "fake_dspy"
    (fake_dspy / "teleprompt").mkdir(parents=True)
    (fake_dspy / "__init__.py").write_text("", encoding="utf-8")
    mipro_file = fake_dspy / "teleprompt" / "mipro_optimizer_v2.py"
    mipro_file.write_text(
        "        # If zero-shot, discard demos\n"
        "        if zeroshot_opt:\n"
        "            demo_candidates = None\n\n"
        "            max_labeled_demos=(LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT if zeroshot else "
        "max_labeled_demos),\n"
        "            max_bootstrapped_demos=(\n"
        "                BOOTSTRAPPED_FEWSHOT_EXAMPLES_IN_CONTEXT if zeroshot else "
        "max_bootstrapped_demos\n"
        "            ),\n",
        encoding="utf-8",
    )
    fake_pkg = SimpleNamespace(__file__=str(fake_dspy / "__init__.py"))
    orig_dspy = sys.modules.get("dspy")
    sys.modules["dspy"] = fake_pkg  # type: ignore[assignment]
    try:
        assert patch_mod.patch_mipro_optimizer() is True
        assert patch_mod.patch_mipro_optimizer() is True  # Idempotent second run!
    finally:
        if orig_dspy is not None:
            sys.modules["dspy"] = orig_dspy

    # 3. apply_gt_corrections.py: no /tmp defaults in source or argparse
    agc_text = (scripts_dir / "apply_gt_corrections.py").read_text(encoding="utf-8")
    assert "/tmp/" not in agc_text

    # 4. slaunch_optimize_pilot.sh: quoted cd path & updated directory name
    pilot_sh = (scripts_dir / "slaunch_optimize_pilot.sh").read_text(encoding="utf-8")
    assert '"/' in pilot_sh and "adaptive-extractor" in pilot_sh
    assert "Adaptive Extractor" not in pilot_sh


# ============================================================================
# Batch 20 (BUG-096..BUG-100): Core, Storage, Ingestion, Chemistry & Extraction
# ============================================================================


def test_batch20_bug096_cli_signal_b904_ollama_and_abstract_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-096: signal_handler, getattr(args, 'config'), B904, ollama, abstract BaseLMProvider."""
    import argparse
    import logging
    import os
    import signal

    from langchain_core.language_models.chat_models import BaseChatModel
    from pydantic import SecretStr

    from ae.core.cli import run_cli_use_case
    from ae.core.config.llm_settings import LLMInstanceConfig, OllamaConfig
    from ae.core.config.loader import load_settings
    from ae.core.exceptions import InvalidDataFormatError
    from ae.core.llm.factory import create_chat_model
    from ae.core.llm.provider import BaseLMProvider
    from ae.core.storage.ground_truth import _load_csv

    # 1. BaseLMProvider cannot be instantiated directly (B024 fixed via @abstractmethod)
    dummy_cfg = LLMInstanceConfig(
        provider="gemini",
        model="gemini-3.8-flash",
        max_retries=1,
        temperature=0.0,
        top_p=0.95,
        enable_cache=False,
    )
    with pytest.raises(TypeError, match="abstract"):
        BaseLMProvider(dummy_cfg)  # type: ignore[abstract]

    # 2. create_chat_model supports provider='ollama'
    ollama_cfg = LLMInstanceConfig(
        provider="ollama",
        model="qwen2.5:7b",
        timeout=30,
        max_retries=1,
        temperature=0.1,
        rate_limit_delay=0.0,
        top_p=0.9,
        enable_cache=False,
        ollama=OllamaConfig(
            ollama_base_url="http://localhost:11434",
            num_ctx=4096,
            num_predict=512,
            repeat_penalty=1.1,
            repeat_last_n=64,
            stream=False,
        ),
    )
    ollama_chat = create_chat_model(ollama_cfg)
    assert isinstance(ollama_chat, BaseChatModel)

    # 3. B904: loader.py and ground_truth.py preserve __cause__
    bad_cfg_dir = tmp_path / "bad_cfg"
    bad_cfg_dir.mkdir()
    (bad_cfg_dir / "core.yaml").write_text("version: not_an_int\n", encoding="utf-8")
    with pytest.raises(ValueError) as ver_exc:
        load_settings(config_path=bad_cfg_dir, load_env_file=False)
    assert ver_exc.value.__cause__ is not None

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(InvalidDataFormatError) as csv_exc:
        _load_csv(empty_csv)
    assert csv_exc.value.__cause__ is not None

    # 4. run_cli_use_case works without --config flag and signal_handler avoids logging
    monkeypatch.chdir(REPO_ROOT)
    warning_msgs: list[str] = []
    cli_logger = logging.getLogger("ae.core.cli")
    orig_warn = cli_logger.warning
    monkeypatch.setattr(
        cli_logger,
        "warning",
        lambda msg, *a, **kw: warning_msgs.append(str(msg)),
    )

    def _exec_sigint(cancel_ev: Any) -> int:
        os.kill(os.getpid(), signal.SIGINT)
        assert cancel_ev.is_set() is True
        return 0

    parser_no_cfg = argparse.ArgumentParser()
    rc = run_cli_use_case(
        argv=[],
        parser=parser_no_cfg,
        build_request_fn=lambda _a, _s, ev: ev,
        execute_use_case_fn=_exec_sigint,
        format_response_fn=lambda r: int(r),
    )
    assert rc == 0
    assert warning_msgs == []
    _ = orig_warn, SecretStr


def test_batch20_bug097_list_agents_mixed_prefixes_and_service_exclusions(tmp_path: Path) -> None:
    """BUG-097: list_agents and get_latest_agent include custom names and exclude service files."""
    import os

    from ae.core.storage.agents import get_latest_agent, list_agents

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()

    old_agent = agents_dir / "agent_20250101_000000.json"
    old_meta = agents_dir / "agent_20250101_000000.meta.json"
    custom_agent = agents_dir / "distilled_20260101_000000.json"
    custom_meta = agents_dir / "distilled_20260101_000000.meta.json"
    run_summary = agents_dir / "run_summary.json"
    ckpt = agents_dir / "task_checkpoint.json"

    for p in (old_agent, old_meta, custom_agent, custom_meta, run_summary, ckpt):
        p.write_text("{}", encoding="utf-8")

    os.utime(old_agent, (1000.0, 1000.0))
    os.utime(custom_agent, (2000.0, 2000.0))
    os.utime(run_summary, (3000.0, 3000.0))
    os.utime(ckpt, (4000.0, 4000.0))

    listed = list_agents(agents_dir, sort_by="created_at")
    assert listed == [custom_agent, old_agent]
    assert get_latest_agent(agents_dir) == custom_agent


def test_batch20_bug098_ingestion_b904_mixed_table_and_self_closing_visual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-098: parse_text B904, mixed/table stage_sub='table', self-closing <visual />."""
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.core.exceptions import (
        GeminiEmptyResponseError,
        GeminiMaxTokensError,
    )
    from ae.core.schema.config import VisualDomainProfileConfig
    from ae.ingestion.parsers.gemini.schemas import (
        Manifest,
        ManifestVisual,
        TableParseResult,
        VisualParseRecord,
    )
    from ae.ingestion.parsers.gemini.stages import parse_text as parse_text_mod
    from ae.ingestion.parsers.gemini.stages import parse_visuals as parse_visuals_mod

    # 1. parse_text silent error retry preserves __cause__ when re-raising initial_max_tokens_exc
    class _EmptyRetryClient:
        def generate_text(self, *args: Any, **kwargs: Any) -> str:
            raise GeminiEmptyResponseError(stage="parse_text", details="empty on retry")

    init_exc = GeminiMaxTokensError(stage="parse_text", details="max tokens")
    chunk_pdf = tmp_path / "c.pdf"
    chunk_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    with pytest.raises(GeminiMaxTokensError) as exc_info:
        parse_text_mod.validate_and_retry_chunk_markdown(
            client=_EmptyRetryClient(),  # type: ignore[arg-type]
            chunk_md="",
            chunk_pdf_path=chunk_pdf,
            start_page=1,
            end_page=1,
            static_system_prompt="p",
            stage_cfg=SimpleNamespace(
                model="gemini-3.8-flash",
                temperature=0.0,
                max_output_tokens=1024,
                media_resolution="low",
                thinking_level=None,
                thinking_budget=None,
                provider="gemini",
            ),
            config=SimpleNamespace(gemini=SimpleNamespace(max_retries=1, retry_delay=0.0)),
            raw_pdf_txt="text",
            doc_name="doc",
            initial_max_tokens_exc=init_exc,
            has_visual_content=False,
        )
    assert isinstance(exc_info.value.__cause__, GeminiEmptyResponseError)

    # 2. parse_single_visual with mixed + default_visual_type='table' uses stage_sub='table'
    captured_sub_stages: list[Any] = []
    ing_cfg = IngestionConfig()
    gemini_adapter_cls = type(ing_cfg.gemini)
    orig_get_stage = gemini_adapter_cls.get_stage_config

    def _spy_get_stage(
        self: Any, stage_name: str, sub_stage: str | None = None
    ) -> Any:
        captured_sub_stages.append((stage_name, sub_stage))
        return orig_get_stage(self, stage_name, sub_stage=sub_stage)

    monkeypatch.setattr(gemini_adapter_cls, "get_stage_config", _spy_get_stage)
    table_profile = VisualDomainProfileConfig(
        name="tbl_prof",
        default_visual_type="table",
        enable_rdkit=False,
        enable_ocsr=False,
    )
    crop = tmp_path / "v.png"
    crop.write_bytes(b"\x89PNG\r\n\x1a\n")

    class _FakeTableClient:
        def generate_structured(self, *args: Any, **kwargs: Any) -> TableParseResult:
            return TableParseResult(content="| A |\n|---|\n| 1 |")

    parse_visuals_mod.parse_single_visual(
        client=_FakeTableClient(),  # type: ignore[arg-type]
        visual=ManifestVisual(id="Fig_1", type="mixed", pages=[1], description="Mixed table"),
        crop_paths=[crop],
        caption="Table 1",
        config=ing_cfg,
        visual_domain_profile=table_profile,
    )
    assert ("parse_visuals", "table") in captured_sub_stages

    # 3. Cached visual enrichment replaces self-closing <visual id="Figure_1" /> in place
    from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint

    svc = VisualParsingService(ingestion_dir=tmp_path / "ing", config=ing_cfg)
    art = ArtifactManager("doc_sc", base_dir=tmp_path / "ing")
    art.save_text(art.text_md_path, 'Intro\n\n<visual id="Figure_1" />\n\nOutro\n')
    art.save_text(art.document_md_path, 'Intro\n\n<visual id="Figure_1" />\n\nOutro\n')
    art.save_json(
        art.manifest_json_path,
        Manifest(visuals=[ManifestVisual(id="Figure_1", type="chart", pages=[1], description="C")]),
    )
    art.save_json(
        art.parsed_visuals_dir / "Figure_1.json",
        VisualParseRecord(
            visual_id="Figure_1",
            status="success",
            rendered_markdown="| X | Y |\n|---|---|\n| 1 | 2 |",
        ),
    )
    art.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint("segment_and_crop_visuals_elements", ing_cfg),
    )
    art.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals", ing_cfg, parse_visuals_subdir=svc.parse_visuals_subdir
        ),
    )
    recs = svc.parse_visuals("doc_sc", ["Figure_1"])
    assert recs["Figure_1"].status == "success"
    updated_md = art.load_text(art.document_md_path)
    assert '<visual id="Figure_1" />' not in updated_md
    assert updated_md.index("| X | Y |") < updated_md.index("Outro")


def test_batch20_bug099_carbene_ch_and_validate_rdkit_false_skips_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """BUG-099: _has_carbene_center detects [CH]; validate_rdkit=False skips RDKit & log."""
    from rdkit import Chem

    from ae.core.config.optimization_settings import IngestionConfig
    from ae.core.schema.config import VisualDomainProfileConfig
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import _has_carbene_center
    from ae.ingestion.parsers.gemini.stages.parse_visuals import parse_single_visual

    # 1. [CH] monosubstituted carbene & NHC detected; ordinary radicals rejected
    ch_carbene = Chem.MolFromSmiles("c1ccccc1[CH]")
    nhc_carbene = Chem.MolFromSmiles("CN1C=CN(C)[C]1")
    benzyl_rad = Chem.MolFromSmiles("c1ccccc1[CH2]")
    assert ch_carbene is not None and _has_carbene_center(ch_carbene) is True
    assert nhc_carbene is not None and _has_carbene_center(nhc_carbene) is True
    assert benzyl_rad is not None and _has_carbene_center(benzyl_rad) is False

    # 2. validate_rdkit=False with active organic profile must skip RDKit validation & log
    ing_cfg = IngestionConfig.model_validate(
        {"gemini": {"molecules": {"validate_rdkit": False}}}
    )
    org_profile = VisualDomainProfileConfig(
        name="org",
        enable_rdkit=True,
        enable_ocsr=True,
    )
    crop = tmp_path / "mol.png"
    crop.write_bytes(b"\x89PNG\r\n\x1a\n")

    class _FakeMolClient:
        def generate_structured(self, *args: Any, **kwargs: Any) -> MolecularParseResult:
            return MolecularParseResult(entities=[ChemicalEntity(label="1", smiles="CCO")])

    with caplog.at_level("INFO", logger="ae.ingestion.parsers.gemini.stages.parse_visuals"):
        res = parse_single_visual(
            client=_FakeMolClient(),  # type: ignore[arg-type]
            visual=ManifestVisual(
                id="Scheme_1", type="molecular_structure", pages=[1], description="S"
            ),
            crop_paths=[crop],
            caption="Scheme 1",
            config=ing_cfg,
            visual_domain_profile=org_profile,
        )
    assert isinstance(res, MolecularParseResult)
    assert not any("Validating" in rec.message and "RDKit" in rec.message for rec in caplog.records)


def test_batch20_bug100_extraction_cli_auto_mtime_history_grounding_defaults_and_pacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-100: --agent auto mtime sort, history agent_messages, match_kind, defaults, pacing."""
    import os
    from unittest.mock import MagicMock

    from ae.core.config.optimization_settings import (
        ExtractionConfig,
        ExtractionExecutionConfig,
    )
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.extraction.cli import extract_command
    from ae.extraction.sanity import check_source_grounding

    # 1. ExtractionExecutionConfig / ExtractionConfig defaults match config/extraction.yaml
    exec_def = ExtractionExecutionConfig()
    ext_def = ExtractionConfig()
    assert exec_def.max_tool_iterations == 8
    assert exec_def.enable_source_tracking is True
    assert exec_def.include_schema_descriptions is True
    assert ext_def.model.temperature == 1.0

    # 2. check_source_grounding preserves match_kind in details even when grounded=True
    rep = check_source_grounding(
        [{"compound_id": "1a"}],
        ["compound 1a was active"],
        document_text="In vitro assay showed compound 1a was active against E. coli.",
    )
    assert rep["grounded_count"] == 1
    assert rep["details"][0]["status"] == "grounded"
    assert rep["details"][0]["match_kind"] == "verbatim_substring"

    # 3. _agent_node fallback history logs agent_messages (including tool_routing_demos)
    class _Out(BaseModel):
        records: list[dict[str, Any]] = []

    recorded_events: list[dict[str, Any]] = []

    class _FakeRecorder:
        def record(self, ev: dict[str, Any]) -> None:
            recorded_events.append(ev)

    fake_llm = FakeChatModel(
        responses=[
            AIMessage(content="done", tool_calls=[]),
        ]
    )
    g_hist = ExtractionGraph(
        llm=fake_llm,
        output_model=_Out,
        history_recorder=_FakeRecorder(),  # type: ignore[arg-type]
        tool_routing_demos=[{"query": "check table", "tool": "parse_visuals"}],
        retry_delay=0.0,
    )
    hist_state: Any = {
        "doc_id": "doc_h",
        "messages": [AIMessage(content="user msg")],
        "doc_text": "hello",
        "tool_iterations": 0,
        "attempted_visuals": [],
        "completed_visuals": [],
        "partial_visuals": [],
        "attempted_hints": {},
        "visual_attempt_counts": {},
        "visual_errors": [],
    }
    g_hist._agent_node(hist_state)
    assert len(recorded_events) == 1
    logged_msgs = recorded_events[0]["messages"]
    assert any("parse_visuals" in str(getattr(m, "content", m)) for m in logged_msgs)

    # 4. Inter-batch pacing in _extract_records_batched and _extract_records_manifest_batched
    class _Rec(BaseModel):
        name: str

    class _RecOut(BaseModel):
        records: list[_Rec] = []

    sleep_calls: list[float] = []
    monkeypatch.setattr("ae.extraction.graph.time.sleep", lambda s: sleep_calls.append(float(s)))

    batch_llm = FakeChatModel(
        structured_responses=[
            _RecOut(records=[_Rec(name="A")]),
            _RecOut(records=[_Rec(name="B")]),
            _RecOut(records=[]),
        ]
    )
    g_batch = ExtractionGraph(
        llm=batch_llm,
        output_model=_RecOut,
        structured_output_batch_size=1,
        retry_delay=0.0,
        inter_batch_delay=0.25,
    )
    batch_state: Any = {"doc_id": "d_b", "messages": [], "doc_text": "A B"}
    res_b = g_batch._extract_records_batched(
        batch_state,
        batch_llm.with_structured_output(_RecOut),
    )
    assert [r.name for r in res_b.records] == ["A", "B"]
    assert sleep_calls == [0.25, 0.25]

    sleep_calls.clear()
    manifest_llm = FakeChatModel(
        structured_responses=[
            _RecOut(records=[_Rec(name="E1")]),
            _RecOut(records=[_Rec(name="E2")]),
        ]
    )
    g_man = ExtractionGraph(
        llm=manifest_llm,
        output_model=_RecOut,
        manifest_first_batching=True,
        manifest_batch_size=1,
        retry_delay=0.0,
        inter_batch_delay=0.5,
    )
    monkeypatch.setattr(g_man, "_extract_entity_manifest", lambda _state: ["E1", "E2"])
    man_state: Any = {"doc_id": "d_m", "messages": [], "doc_text": "E1 E2"}
    res_m = g_man._extract_records_manifest_batched(
        man_state,
        _RecOut,
        is_source_tracked=False,
    )
    assert [r.name for r in res_m.records] == ["E1", "E2"]
    assert sleep_calls == [0.5]

    # 5. ae-extract --agent auto selects newest matching agent by st_mtime (not name)
    from ae.core.config.settings import Settings

    cfg_dir = build_isolated_config_dir(tmp_path)
    schema = SchemaConfig(
        name="auto_sel",
        fields={"compound_id": FieldSpec(type=str, description="ID")},
        compare_fields=["compound_id"],
    )
    save_schema_to_yaml(schema, cfg_dir / "schema.yaml")
    loaded_cfg = Settings.load(config_path=cfg_dir, load_env_file=False)
    schema_hash = schema.get_schema_hash()
    instr_path = loaded_cfg.paths.baseline_prompt_file
    instr_text = instr_path.read_text(encoding="utf-8").strip()
    instr_hash = hashlib.sha256(instr_text.encode("utf-8")).hexdigest()[:12]

    agents_dir = loaded_cfg.paths.agents_dir
    agents_dir.mkdir(parents=True, exist_ok=True)
    # Lexicographically larger name ('z_old.json') has OLDER mtime than 'agent_newer.json'
    older_z = agents_dir / "z_old.json"
    newer_a = agents_dir / "agent_newer.json"
    for p in (older_z, newer_a):
        p.write_text("{}", encoding="utf-8")
        p.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "schema_hash": schema_hash,
                    "instruction_hash": instr_hash,
                }
            ),
            encoding="utf-8",
        )
    os.utime(older_z, (1000.0, 1000.0))
    os.utime(newer_a, (2000.0, 2000.0))
    loaded_cfg.paths.ingestion_dir.mkdir(parents=True, exist_ok=True)
    (loaded_cfg.paths.ingestion_dir / "doc_auto.md").write_text("hello", encoding="utf-8")

    selected_agents: list[Path] = []
    from ae.extraction.manager import AgentManager

    def _fake_load_agent(_self: Any, p: Path, **_kw: Any) -> Any:
        selected_agents.append(Path(p))
        return MagicMock()

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setattr(AgentManager, "load_agent_as_object", _fake_load_agent)
    rc = extract_command(["--config", str(cfg_dir), "--agent", "auto", "--dry-run"])
    assert rc == 0
    assert selected_agents == [newer_a]


def test_batch21_bug101_semopt_cli_val_split_warning_selection_metric_and_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (
        "BUG-101: semopt CLI warns on missing val_split, forwards selection_metric, initializes "
        "_residual_judge_cost_usd."
    )
    from unittest.mock import MagicMock

    from ae.core.config.llm_settings import ConfigurableModelSpec
    from ae.core.storage import splits as splits_mod
    from ae.semantic_optimization.cli import main as semopt_main
    from ae.semantic_optimization.client import SemanticOptimizationClient
    from ae.semantic_optimization.context import RunContext

    cfg_dir = build_isolated_config_dir(tmp_path)
    sem_yaml = yaml.safe_load((cfg_dir / "semantic_optimization.yaml").read_text(encoding="utf-8"))
    sem_yaml["semantic_optimization"]["execution"]["val_split"] = "broken_val_split"
    sem_yaml["semantic_optimization"]["execution"]["selection_metric"] = "macro_f1"
    sem_yaml["semantic_optimization"]["execution"].pop("step_size", None)
    sem_yaml["semantic_optimization"]["execution"].pop("f1_threshold", None)
    (cfg_dir / "semantic_optimization.yaml").write_text(
        yaml.safe_dump(sem_yaml, sort_keys=False), encoding="utf-8"
    )
    (cfg_dir / "splits.json").write_text(
        '{"train": ["d1"], "val": ["d2"], "test": []}', encoding="utf-8"
    )
    (cfg_dir / "ground_truth.csv").write_text(
        "pdf,record_id\nd1.pdf,R1\nd2.pdf,R2\n", encoding="utf-8"
    )
    core_yaml = yaml.safe_load((cfg_dir / "core.yaml").read_text(encoding="utf-8"))
    core_yaml["paths"]["splits_file"] = str(cfg_dir / "splits.json")
    core_yaml["paths"]["ground_truth_file"] = str(cfg_dir / "ground_truth.csv")
    (cfg_dir / "core.yaml").write_text(yaml.safe_dump(core_yaml, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    orig_load_split = splits_mod.load_split_ordered

    def _fail_val_split(path: Path, split_name: str) -> list[str]:
        if split_name == "broken_val_split":
            raise ValueError("corrupt val split")
        return orig_load_split(path, split_name)

    monkeypatch.setattr(splits_mod, "load_split_ordered", _fail_val_split)

    captured_reqs: list[Any] = []
    from ae.semantic_optimization.use_case import (
        SemanticOptimizationResponse,
        SemanticOptimizationUseCase,
    )

    monkeypatch.setattr(
        SemanticOptimizationClient, "from_settings", classmethod(lambda cls, s: MagicMock())
    )
    monkeypatch.setattr(
        SemanticOptimizationUseCase,
        "execute",
        lambda self, req: captured_reqs.append(req) or SemanticOptimizationResponse(success=True),
    )

    rc = semopt_main(["run", "--config", str(cfg_dir)])
    captured_io = capsys.readouterr()
    assert rc == 0
    assert "broken_val_split" in captured_io.err
    assert len(captured_reqs) == 1
    assert captured_reqs[0].selection_metric == "macro_f1"
    assert captured_reqs[0].f1_threshold == 0.98
    assert captured_reqs[0].step_size == 4

    # RunContext declares _residual_judge_cost_usd and preserves selection_metric
    ctx = RunContext(
        task_name="t",
        doc_ids=["d1"],
        gt_path=cfg_dir / "ground_truth.csv",
        ingestion_dir=tmp_path / "ing",
        baseline_prompt_path=cfg_dir / "baseline_instruction.txt",
        schema_path=cfg_dir / "schema.yaml",
        re_client=MagicMock(),
        artifacts_dir=tmp_path / "art",
        selection_metric="macro_f1",
    )
    assert ctx._residual_judge_cost_usd == 0.0
    assert ctx.selection_metric == "macro_f1"

    # SemanticOptimizationClient handles LLMInstanceConfig cleanly
    client = SemanticOptimizationClient(
        config=ConfigurableModelSpec(
            provider="gemini", model="gemini-3.8-flash"
        ).to_instance_config()
    )
    assert client.re_config is None


def test_batch21_bug102_d2_unit_pairs_gt_cols_empty_active_ids_and_dspylm_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (
        "BUG-102: unit_pairs coupling, get_gt_columns_to_keep/optional fields, active_norm_ids=[], "
        "DSPyLMAdapter in visual_prep, S110 debug log."
    )
    from unittest.mock import MagicMock

    from ae.core.config.llm_settings import ConfigurableModelSpec, LLMInstanceConfig
    from ae.core.llm.provider import DSPyLMAdapter
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.steps import consolidation as cons_mod
    from ae.semantic_optimization.steps import generalization as gen_mod
    from ae.semantic_optimization.steps import visual_prep as vp_mod

    # 1. _get_related_changed_fields respects explicit SchemaConfig.unit_pairs
    related = gen_mod._get_related_changed_fields(
        ["compound_id", "mic", "mic_units"],
        {"column:mic"},
        unit_pairs=[("mic", "mic_units")],
    )
    assert "mic" in related and "mic_units" in related

    # 2. Empty context.doc_ids == [] -> active_norm_ids=set() does NOT read all disk files or count
    # all_gt_doc_ids
    cfg_dir = build_isolated_config_dir(tmp_path)
    schema_yaml_path = cfg_dir / "schema.yaml"
    schema_yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "d2_test",
                "fields": {
                    "compound_id": {"type": "str", "required": True},
                    "mic": {"type": "str", "required": False},
                    "mic_units": {"type": "str", "required": False},
                    "optional_note": {"type": "str", "required": False},
                },
                "compare_fields": ["compound_id", "mic", "mic_units"],
                "unit_pairs": [["mic", "mic_units"]],
                "row_converter": {"mic": ["raw_mic_col"]},
                "float_tolerance": 0.05,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    gt_path = tmp_path / "gt.csv"
    # GT CSV has raw_mic_col (mapped via row_converter) and omits optional_note
    gt_path.write_text(
        "pdf,compound_id,raw_mic_col,mic_units,unused_extra\ndoc_1.pdf,C1,10,ug/mL,ignore\n",
        encoding="utf-8",
    )
    ing_dir = tmp_path / "ing"
    ing_dir.mkdir(parents=True)
    art_dir = tmp_path / "art"

    ctx_empty = RunContext(
        task_name="d2_test",
        doc_ids=[],
        gt_path=gt_path,
        ingestion_dir=ing_dir,
        baseline_prompt_path=cfg_dir / "baseline_instruction.txt",
        schema_path=schema_yaml_path,
        re_client=MagicMock(),
        artifacts_dir=art_dir,
        interactive=False,
    )
    kept_cols = ctx_empty.get_gt_columns_to_keep(
        ["pdf", "compound_id", "raw_mic_col", "mic_units", "unused_extra"]
    )
    assert "raw_mic_col" in kept_cols
    assert "unused_extra" not in kept_cols

    # Seed disk artifacts for doc_1 that MUST be excluded when doc_ids=[]
    pos_rows_dir = ctx_empty.artifacts.get_phase_dir("positive", "rows")
    pos_rows_dir.mkdir(parents=True, exist_ok=True)
    (pos_rows_dir / "doc_1.json").write_text(
        json.dumps({"rows": [{"row_id": "row_1", "Row_Instantiation_Trigger": "bad_leak"}]}),
        encoding="utf-8",
    )
    pos_cols_dir = ctx_empty.artifacts.get_phase_dir("positive", "columns")
    pos_cols_dir.mkdir(parents=True, exist_ok=True)
    (pos_cols_dir / "doc_1_row_1.json").write_text(
        json.dumps({"fields": [{"field_name": "mic", "Semantic_Core": "leak"}]}),
        encoding="utf-8",
    )

    pos_r, neg_r = gen_mod._collect_pos_neg_rows(ctx_empty, set())
    pos_c, neg_c = gen_mod._collect_pos_neg_cols(ctx_empty, set())
    assert pos_r == [] and neg_r == []
    assert pos_c == [] and neg_c == []

    # Optional field missing from GT CSV still gets column consolidation artifact
    cons_mod.run_consolidation(ctx_empty)
    opt_cons = ctx_empty.artifacts.get_path("consolidation", "columns", "optional_note.json")
    assert opt_cons.exists()

    # 3. S110 debug log on corrupt ResidualDocReport
    res_dir = ctx_empty.artifacts.get_phase_dir("positive", "residual")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")
    with caplog.at_level("DEBUG", logger="ae.semantic_optimization.steps.generalization"):
        loaded_reps = gen_mod._load_residual_doc_diagnostics(ctx_empty)
    assert loaded_reps == {}
    assert any("corrupt.json" in rec.message for rec in caplog.records)

    # 4. visual_prep unwraps DSPyLMAdapter.provider._config
    fake_provider = SimpleNamespace(
        model="gemini-3.8-flash",
        _config=ConfigurableModelSpec(
            provider="gemini", model="gemini-3.8-flash"
        ).to_instance_config(),
    )
    adapter = DSPyLMAdapter(fake_provider)  # type: ignore[arg-type]
    ctx_vp = RunContext(
        task_name="d2_test",
        doc_ids=["doc_1"],
        gt_path=gt_path,
        ingestion_dir=ing_dir,
        baseline_prompt_path=cfg_dir / "baseline_instruction.txt",
        schema_path=schema_yaml_path,
        re_client=MagicMock(),
        artifacts_dir=tmp_path / "art2",
        tier_4a_lm=adapter,
        config_path=cfg_dir,
        interactive=False,
    )
    captured_cfgs: list[LLMInstanceConfig] = []

    class _StopAfterModel(RuntimeError):
        pass

    def _spy_create_chat_model(cfg: LLMInstanceConfig, **_kw: Any) -> Any:
        captured_cfgs.append(cfg)
        raise _StopAfterModel("spy")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setattr("ae.core.llm.factory.create_chat_model", _spy_create_chat_model)
    vp_mod.prepare_document_visuals(
        norm_doc_id="doc_1",
        raw_text='<visual id="Fig_1" type="table">\n> Cap\n</visual>',
        gt_table_csv="row_id,compound_id\nrow_1,C1\n",
        context=ctx_vp,
        doc_repo=MagicMock(),
    )
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0] is fake_provider._config


def test_batch21_bug103_syntactic_dry_run_no_llms_distill_metadata_and_doc_id_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-103: --dry-run skips setup_language_models, val_limit=total_load-train_split, distill "
        "metadata, doc_id with spaces."
    )
    from unittest.mock import MagicMock

    from ae.core.schema import load_schema_complete
    from ae.syntactic_optimization import dataset_builder as db_mod
    from ae.syntactic_optimization.cli import optimize_command
    from ae.syntactic_optimization.distiller import _example_doc_id
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        OptimizeAgentResponse,
        SyntacticOptimizationUseCase,
    )

    # 1. Dead get_global_snapshot removed
    assert not hasattr(db_mod, "get_global_snapshot")

    # 2. _example_doc_id preserves spaces inside <!-- document_id: ... -->
    ex = SimpleNamespace(document_text="<!-- document_id: Paper 123 (v2) -->\nContent")
    assert _example_doc_id(ex, 0) == "Paper 123 (v2)"

    # 3. --dry-run runs WITHOUT API keys and WITHOUT calling setup_language_models; val_limit =
    # total_load - train_split
    cfg_dir = build_isolated_config_dir(tmp_path)
    syn_yaml = yaml.safe_load((cfg_dir / "syntactic_optimization.yaml").read_text(encoding="utf-8"))
    syn_yaml["syntactic_optimization"]["total_load"] = 15
    syn_yaml["syntactic_optimization"]["train_split"] = 9
    (cfg_dir / "syntactic_optimization.yaml").write_text(
        yaml.safe_dump(syn_yaml, sort_keys=False), encoding="utf-8"
    )
    ing_dir = tmp_path / "data" / "interim" / "ingestion"
    ing_dir.mkdir(parents=True, exist_ok=True)
    (ing_dir / "d1.md").write_text("# Doc 1\n", encoding="utf-8")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "ae.syntactic_optimization.cli.setup_language_models",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("setup_language_models must not run on --dry-run")
        ),
    )
    captured_reqs: list[OptimizeAgentRequest] = []
    monkeypatch.setattr(
        SyntacticOptimizationUseCase,
        "execute",
        lambda self, req: captured_reqs.append(req)
        or OptimizeAgentResponse(
            success=True,
            final_metrics={"train_size": 1, "val_size": 1},
            trial_count=0,
            optimization_config={},
        ),
    )

    rc = optimize_command(
        ["--config", str(cfg_dir), "--optimizer", "distill", "--dry-run", "--no-mlflow"]
    )
    assert rc == 0
    assert len(captured_reqs) == 1
    req = captured_reqs[0]
    assert req.optimizer == "distill"
    assert req.val_limit == 6  # 15 - 9
    assert req.student_lm is None
    assert "Distilled" in (req.description or "")

    # 4. _build_optimization_config exposes distill_* params when optimizer="distill"
    bundle = load_schema_complete(
        cfg_dir / "schema.yaml",
        instruction_path=cfg_dir / "baseline_instruction.txt",
    )
    uc = SyntacticOptimizationUseCase(dataset_builder=MagicMock(), agent_manager=MagicMock())
    dist_req = OptimizeAgentRequest(
        task=bundle,
        signature_class=bundle.signature,
        gt_path=cfg_dir / "ground_truth.csv",
        split_path=cfg_dir / "splits.json",
        student_lm=None,
        num_trials=27,
        seed=42,
        num_candidates=9,
        max_bootstrapped_demos=0,
        max_labeled_demos=1,
        minibatch=False,
        minibatch_size=4,
        view_data_batch_size=1,
        metric_threshold=1.0,
        init_temperature=1.0,
        max_errors=3,
        optimizer="distill",
        distill_max_iterations=5,
        distill_min_improvement=0.01,
        distill_max_tool_demos=2,
        distill_max_extraction_demos=4,
        distill_max_patch_rules=7,
        distill_cache_teacher_traces=False,
    )
    opt_cfg = uc._build_optimization_config(dist_req, train_size=3, val_size=2)
    assert opt_cfg["optimizer"] == "distill"
    assert opt_cfg["distill_max_iterations"] == 5
    assert opt_cfg["distill_min_improvement"] == 0.01
    assert opt_cfg["distill_max_tool_demos"] == 2
    assert opt_cfg["distill_max_extraction_demos"] == 4
    assert opt_cfg["distill_max_patch_rules"] == 7
    assert opt_cfg["distill_cache_teacher_traces"] is False
    assert "num_trials" not in opt_cfg


def test_batch21_bug104_hitl_audit_summary_stats_and_validator_compare_lru_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (
        "BUG-104: audit_summary records soft_sample_rate/judge_yes_soft_total/total_queue_items; "
        "_validator_compare_cache is LRU and skips caching exceptions."
    )
    from ae.core.evaluation.hitl_audit import (
        apply_audit_verdicts,
        build_blind_audit_queue,
        load_audit_verdicts_and_keys,
        save_blind_audit_queue,
    )
    from ae.core.schema.validators import FieldValidatorSpec

    # 1. audit_summary preserves soft_sample_rate, judge_yes_soft_total, total_queue_items
    soft_pairs = [
        {
            "status": "tp",
            "pred_index": idx,
            "gt_index": idx,
            "pred": {"organism": f"S. {idx}"},
            "gold": {"organism": f"Staph {idx}"},
            "matched_fields": ["organism"],
            "strict_matched_fields": [],
            "soft_matched_fields": ["organism"],
            "soft_match_details": {
                "organism": {
                    "method": "semantic_judge",
                    "pred": f"S. {idx}",
                    "gold": f"Staph {idx}",
                }
            },
            "mismatched_fields": {},
            "judge_reasoning": {},
        }
        for idx in range(5)
    ]
    report = {
        "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
        "doc_ids": ["d1"],
        "slices": {},
        "variants": {
            "post_audit": {
                "overall": {
                    "doc_ids": ["d1"],
                    "per_field_f1": {"organism": 1.0},
                },
                "slices": {},
                "per_doc": {
                    "d1": {
                        "semantic_f1": 1.0,
                        "semantic_precision": 1.0,
                        "semantic_recall": 1.0,
                        "tp": 5,
                        "fp": 0,
                        "fn": 0,
                        "fields": {"organism": 1.0},
                        "field_correct": {"organism": 5},
                        "field_total": {"organism": 5},
                        "pair_results": soft_pairs,
                    }
                },
            }
        },
    }
    queue = build_blind_audit_queue(report, soft_sample_rate=0.2, seed=42)
    assert queue["stats"]["judge_yes_soft_total"] == 5
    assert queue["stats"]["judge_yes_soft_sampled"] == 1
    q_path, _ = save_blind_audit_queue(queue, tmp_path / "q.json")
    raw_verdicts, key_map = load_audit_verdicts_and_keys(q_path)
    raw_verdicts["items"][0]["verdict"] = "YES"
    audited = apply_audit_verdicts(report, raw_verdicts, key_map=key_map)
    summary = audited["audit_summary"]
    assert summary["soft_sample_rate"] == pytest.approx(0.2)
    assert summary["judge_yes_soft_total"] == 5
    assert summary["judge_yes_soft_sampled"] == 1
    assert summary["total_queue_items"] == 1

    # 2. RecordMatcher._validator_compare_cache is LRU bounded by max_cache_size and does NOT cache
    # exceptions
    matcher = RecordMatcher(
        fields_to_compare=["val"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
        field_validators={"val": [FieldValidatorSpec(name="numeric_quantity")]},
        max_cache_size=2,
    )
    assert isinstance(matcher._validator_compare_cache, OrderedDict)
    assert matcher._compare_via_validators("val", "10", "10.0") == (True, None)
    assert matcher._compare_via_validators("val", "20", "20.0") == (True, None)
    assert matcher._compare_via_validators("val", "30", "30.0") == (True, None)
    assert len(matcher._validator_compare_cache) == 2
    assert ("val", "10", "10.0") not in matcher._validator_compare_cache

    import ae.core.schema.validators as val_mod

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("validator exploded")

    monkeypatch.setattr(val_mod, "compare_field_values_via_validator", _boom)
    with caplog.at_level("DEBUG", logger="ae.core.evaluation.matcher"):
        res_err = matcher._compare_via_validators("val", "bad_a", "bad_b")
    assert res_err == (None, None)
    assert ("val", "bad_a", "bad_b") not in matcher._validator_compare_cache
    assert any("validator exploded" in rec.message for rec in caplog.records)













