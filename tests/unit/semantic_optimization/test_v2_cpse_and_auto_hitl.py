(
    "Unit tests for Layer 2 v2 upgrades: CPSE field.description & clean SemOpt (auto, 0 HITL) "
    "separation."
)

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import BaseModel, Field

from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.extraction.graph import ExtractionGraph
from ae.semantic_optimization.context import RunContext
from ae.semantic_optimization.graph import SemanticOptimizationGraph
from ae.semantic_optimization.models import (
    ColumnInstructions,
    GeneralizedColumnsOutput,
    REConflict,
    ResolutionOption,
    SchemaRefinementOutput,
)
from ae.semantic_optimization.steps.schema_refinement import (
    apply_schema_refinements,
    synthesize_compact_field_description,
)


class _CpseRec(BaseModel):
    organism: str = Field(description="Standardized full Latin species name (never abbreviated).")


class _CpseOut(BaseModel):
    records: list[_CpseRec] = Field(default_factory=list)


@pytest.mark.unit
def test_cpse_synthesize_and_apply_preserves_schema_hash() -> None:
    base = SchemaConfig(
        name="bio",
        fields={
            "organism": FieldSpec(type=str, required=True, description="Initial organism desc"),
            "mic": FieldSpec(type=float, required=False),
        },
        compare_fields=["organism", "mic"],
    )
    base_hash = base.get_schema_hash()

    compiled = {
        "organism": GeneralizedColumnsOutput(
            Semantic_Core_generalized="Target bacterial strain species name.",
            Instructions=ColumnInstructions(
                Transformation_Instructions=[
                    "Expand abbreviated genus names (e.g. S. aureus -> Staphylococcus aureus)."
                ],
                Column_Inclusion_Instructions=["Include strain suffix when specified in tables."],
            ),
        )
    }
    desc = synthesize_compact_field_description(compiled["organism"], max_chars=240)
    assert desc is not None
    assert "Target bacterial strain species name." in desc
    assert len(desc) <= 240

    refined = apply_schema_refinements(
        base,
        SchemaRefinementOutput(fields=[]),
        column_profiles={},
        compiled_columns=compiled,
        update_descriptions=True,
        max_description_chars=240,
    )
    assert refined.get_schema_hash() == base_hash
    assert "Expand abbreviated genus names" in (refined.fields["organism"].description or "")


@pytest.mark.unit
def test_extraction_graph_cpse_prompt_respects_flag_and_truncates(tmp_path: Path) -> None:
    graph_off = ExtractionGraph(llm=MagicMock(), output_model=_CpseOut, ingestion_dir=tmp_path)
    assert "Standardized full Latin species name" not in graph_off._build_system_prompt("Sys")
    assert "Standardized full Latin species name" not in graph_off._format_schema_summary()

    graph_on = ExtractionGraph(
        llm=MagicMock(),
        output_model=_CpseOut,
        ingestion_dir=tmp_path,
        include_schema_descriptions=True,
        distilled_field_descriptions={"organism": "X" * 600},
    )
    sys_prompt = graph_on._build_system_prompt("Sys")
    assert "X" * 497 + "..." in sys_prompt
    assert "X" * 510 not in sys_prompt


@pytest.mark.unit
def test_semopt_auto_mode_isolates_store_and_blocks_mutations(tmp_path: Path) -> None:
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame({"pdf": ["doc1"], "organism": ["S. aureus"]}).to_csv(gt_path, index=False)

    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("Extract organism.", encoding="utf-8")

    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: bio\nfields:\n  organism:\n    type: str\ncompare_fields:\n  - organism\n",
        encoding="utf-8",
    )

    ingest_dir = tmp_path / "ingest"
    ingest_dir.mkdir()
    doc_file = ingest_dir / "doc1.md"
    doc_file.write_text("<!-- document_id: doc1 -->\n\nOriginal MD content.", encoding="utf-8")

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    # Pre-seed human expert_rulings.json — auto mode must NEVER read or write it
    human_store = art_dir / "expert_rulings.json"
    human_store.write_text(
        json.dumps(
            [
                {
                    "conflict_id": "human_only",
                    "scope": "column:organism",
                    "action_type": "ADD_CONDITION",
                    "decision_text": "SECRET_HUMAN_RULE",
                }
            ]
        ),
        encoding="utf-8",
    )

    ctx = RunContext(
        task_name="bio",
        doc_ids=["doc1"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=MagicMock(),
        artifacts_dir=art_dir,
        interactive=False,
        hitl_mode="auto",
    )
    assert ctx.hitl_mode == "auto"
    assert ctx.rulings_store.storage_path.name == "auto_resolutions.json"
    assert not ctx.rulings_store.rulings  # did NOT load human expert_rulings.json

    # Even if an option proposes PATCH_GT_CELL or PATCH_INGESTED_MD, auto mode refuses to mutate
    # files
    conflict = REConflict(
        conflict_id="c_mutate_attempt",
        scope="column:organism",
        conflict_type="TEXT_VS_GT_MISMATCH",
        explanation="Prose has S. aureus; GT has S. aureus.",
        document_id="doc1",
        row_id="row_1",
        options=[
            ResolutionOption(
                action_type="PATCH_GT_CELL",
                label="Mutate GT",
                proposed_rule_or_value="E. coli",
            ),
            ResolutionOption(
                action_type="PATCH_INGESTED_MD",
                label="Mutate MD",
                proposed_rule_or_value="Patched",
            ),
            ResolutionOption(
                action_type="GENERALIZE",
                label="Keep rule",
                proposed_rule_or_value="Normalize species conservatively.",
            ),
        ],
    )
    ruling, needs_recompute = ctx.resolver.resolve(conflict)
    assert needs_recompute is False
    assert ruling.action_type == "GENERALIZE"
    assert ctx.resolver.human_interventions == 0
    assert doc_file.read_text(encoding="utf-8").endswith("Original MD content.")
    assert pd.read_csv(ctx.active_gt_path)["organism"].tolist() == ["S. aureus"]

    # Graph finalize logs hitl_mode and human_interventions
    graph = SemanticOptimizationGraph(context=ctx, train_doc_ids=["doc1"])
    graph._finalize(
        {
            "current_iteration": 1,
            "best_iteration": 1,
            "best_f1": 0.9,
            "best_prompt": "best prompt",
            "val_f1_history": [0.9],
            "train_doc_ids": ["doc1"],
            "val_doc_ids": [],
            "context": ctx,
        }
    )
    metrics_path = ctx.artifacts.get_phase_dir("compilation") / "iteration_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["hitl_mode"] == "auto"
    assert metrics["human_interventions"] == 0


@pytest.mark.unit
def test_cpse_compiles_descriptions_even_when_constraint_inference_fails(tmp_path: Path) -> None:
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.semantic_optimization.steps.schema_refinement import run_schema_refinement

    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: bio\n"
        "float_tolerance: 0.05\n"
        "fields:\n"
        "  organism:\n"
        "    type: str\n"
        "    description: Base organism.\n"
        "compare_fields:\n"
        "  - organism\n",
        encoding="utf-8",
    )
    gt_path = tmp_path / "gt.csv"
    df_gt = pd.DataFrame({"pdf": ["doc1"], "organism": ["Staphylococcus aureus"]})
    df_gt.to_csv(gt_path, index=False)

    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("Extract organism.", encoding="utf-8")

    ctx = RunContext(
        task_name="bio",
        doc_ids=["doc1"],
        gt_path=gt_path,
        ingestion_dir=tmp_path,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=MagicMock(),
        artifacts_dir=tmp_path / "art",
        compile_column_rules_to_schema_descriptions=True,
        max_field_description_chars=240,
        interactive=False,
        hitl_mode="auto",
    )
    ctx.generated_schema_path = tmp_path / "art" / "generated_schema.yaml"
    ctx.generated_prompt_path = tmp_path / "art" / "generated_instruction.txt"

    compiled = {
        "organism": GeneralizedColumnsOutput(
            Semantic_Core_generalized="Target bacterial species name.",
            Instructions=ColumnInstructions(
                Transformation_Instructions=["Expand S. aureus -> Staphylococcus aureus."],
            ),
        )
    }
    ctx.artifacts.load_or_compute = MagicMock(
        side_effect=RuntimeError("SchemaConstraintInference timeout")
    )

    out_path = run_schema_refinement(
        context=ctx,
        df_gt=df_gt,
        id_col="pdf",
        compiled_columns=compiled,
        final_prompt="ORGANISM\n\nInclude:\n- Target bacterial species name.",
    )
    assert out_path is not None and out_path.exists()
    refined = load_schema_from_yaml(out_path)
    assert "Expand S. aureus -> Staphylococcus aureus." in (
        refined.fields["organism"].description or ""
    )


@pytest.mark.unit
def test_interactive_conflict_resolver_non_interactive_also_blocks_mutations(
    tmp_path: Path,
) -> None:
    from ae.semantic_optimization.hitl import InteractiveConflictResolver, RulingsStore

    gt_editor = MagicMock()
    md_editor = MagicMock()
    resolver = InteractiveConflictResolver(
        gt_editor=gt_editor,
        rulings_store=RulingsStore(storage_path=tmp_path / "rulings.json"),
        md_editor=md_editor,
        hitl_mode="auto",
    )
    conflict = REConflict(
        conflict_id="c_no_mutate",
        scope="column:organism",
        conflict_type="TEXT_VS_GT_MISMATCH",
        explanation="Mismatch",
        document_id="doc1",
        row_id="row_1",
        options=[
            ResolutionOption(
                action_type="PATCH_GT_CELL", label="Mutate GT", proposed_rule_or_value="X"
            ),
            ResolutionOption(
                action_type="PATCH_INGESTED_MD", label="Mutate MD", proposed_rule_or_value="Y"
            ),
            ResolutionOption(
                action_type="GENERALIZE", label="Generalize", proposed_rule_or_value="Safe rule"
            ),
        ],
    )
    ruling, _ = resolver.resolve(conflict)
    assert ruling.action_type == "GENERALIZE"
    gt_editor.patch_cell.assert_not_called()
    md_editor.patch_document.assert_not_called()

    # Also verify RunContext(interactive=False) without explicit hitl_mode propagates
    # hitl_mode="auto"
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame({"pdf": ["doc1"], "organism": ["S. aureus"]}).to_csv(gt_path, index=False)
    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("Extract organism.", encoding="utf-8")
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: bio\n"
        "float_tolerance: 0.05\n"
        "fields:\n"
        "  organism:\n"
        "    type: str\n"
        "compare_fields:\n"
        "  - organism\n",
        encoding="utf-8",
    )
    ctx = RunContext(
        task_name="bio",
        doc_ids=["doc1"],
        gt_path=gt_path,
        ingestion_dir=tmp_path,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=MagicMock(),
        artifacts_dir=tmp_path / "art_ctx",
        interactive=False,
    )
    assert ctx.hitl_mode == "auto"
    ruling_ctx, _ = ctx.resolver.resolve(conflict)
    assert ruling_ctx.action_type == "GENERALIZE"


@pytest.mark.unit
def test_auto_hitl_blocks_unpack_visual_and_resets_auto_resolutions_on_fresh_run(
    tmp_path: Path,
) -> None:
    (
        "BUG-077: UNPACK_VISUAL_IN_MD is blocked in auto mode and stale auto_resolutions.json is "
        "ignored when resume=False."
    )
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame({"pdf": ["doc1"], "organism": ["S. aureus"]}).to_csv(gt_path, index=False)
    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("Extract organism.", encoding="utf-8")
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: bio\nfields:\n  organism:\n    type: str\ncompare_fields:\n  - organism\n",
        encoding="utf-8",
    )
    ingest_dir = tmp_path / "ingest"
    ingest_dir.mkdir()
    (ingest_dir / "doc1.md").write_text("<!-- document_id: doc1 -->\nText", encoding="utf-8")

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    auto_path = art_dir / "auto_resolutions.json"
    auto_path.write_text(
        json.dumps(
            {
                "rulings": [
                    {
                        "conflict_id": "c_unpack",
                        "scope": "column:organism",
                        "conflict_type": "SUSPECTED_INGESTION_DEFECT",
                        "action_type": "GENERALIZE",
                        "decision_text": "STALE_RULE",
                    }
                ],
                "ignored_examples": [],
            }
        ),
        encoding="utf-8",
    )

    ctx = RunContext(
        task_name="bio",
        doc_ids=["doc1"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=MagicMock(),
        artifacts_dir=art_dir,
        resume=False,
        interactive=False,
        hitl_mode="auto",
    )
    assert not ctx.rulings_store.rulings

    conflict = REConflict(
        conflict_id="c_unpack",
        scope="column:organism",
        conflict_type="SUSPECTED_INGESTION_DEFECT",
        explanation="Table 1 not unpacked.",
        document_id="doc1",
        row_id="row_1",
        options=[
            ResolutionOption(
                action_type="UNPACK_VISUAL_IN_MD",
                label="Unpack visual",
                proposed_rule_or_value="Unpack Table_1",
            ),
        ],
    )
    ruling, needs_recompute = ctx.resolver.resolve(conflict)
    assert needs_recompute is False
    assert ruling.action_type == "IGNORE_CASE"

