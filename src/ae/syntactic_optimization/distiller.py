"""Lightweight error-driven Teacher->Student prompt & routing distiller (Layer 3 v2)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, Field

from ae.core.schema.loader import save_schema_to_yaml
from ae.core.utils import atomic_write_json

logger = logging.getLogger(__name__)

_FORBIDDEN_PROTOCOL_PATTERNS = (
    re.compile(r"\bfinalize(?:[\s_-]+evidence)\b", re.IGNORECASE),
    re.compile(r"\bVISUAL[\s_-]+PARSING[\s_-]+POLICY\b", re.IGNORECASE),
    re.compile(r"\bDOMAIN[\s_-]+EXTRACTION[\s_-]+TOOLS\b", re.IGNORECASE),
    re.compile(
        r"\b(?:skip|disable|bypass|ignore|avoid|omit|suppress|forbid|prohibit|"
        r"never\s+(?:call|use|invoke|run)|do\s+not\s+(?:call|use|invoke|run)|"
        r"don't\s+(?:call|use|invoke|run)|stop\s+(?:calling|using|invoking|running))\b"
        r"[^.!?\n]{0,40}"
        r"\b(?:parse[\s_-]+visuals?|visual[\s_-]+pars(?:ing|er)|domain[\s_-]+(?:extraction[\s_-]+)?tools?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:parse[\s_-]+visuals?|visual[\s_-]+pars(?:ing|er)|domain[\s_-]+(?:extraction[\s_-]+)?tools?)\b"
        r"[^.!?\n]{0,30}"
        r"\b(?:must\s+not|should\s+not|never|skipped|disabled|ignored|avoided|bypassed)\b",
        re.IGNORECASE,
    ),
)


@dataclass
class DistillationConfig:
    """Hyperparameters for the error-driven Teacher->Student distiller."""

    max_iterations: int = 4
    min_improvement: float = 0.005
    max_tool_demos: int = 3
    max_extraction_demos: int = 3
    max_patch_rules: int = 6
    max_field_description_chars: int = 400
    seed: int = 42
    cache_teacher_traces: bool = True
    pareto_field_regression_tolerance: float = 0.05
    strict_regression_tolerance: float = 0.02


class ContrastiveGapReport(BaseModel):
    """Structured diagnostic separating Teacher_OK vs Student_FAIL error classes."""

    tool_gaps: List[Dict[str, Any]] = Field(default_factory=list)
    row_gaps: List[Dict[str, Any]] = Field(default_factory=list)
    field_gaps: List[Dict[str, Any]] = Field(default_factory=list)
    summary_stats: Dict[str, Any] = Field(default_factory=dict)


class StudentDistillationPatch(BaseModel):
    """Bounded, protocol-isolated Student update proposed from contrastive diffs."""

    global_rules_add: List[str] = Field(default_factory=list)
    field_description_updates: Dict[str, str] = Field(default_factory=dict)
    tool_routing_demos: List[Dict[str, Any]] = Field(default_factory=list)
    extraction_demos: List[Dict[str, Any]] = Field(default_factory=list)
    rationale: str = ""


@dataclass
class DistillationResult:
    """Final outcome of an ErrorDrivenDistiller run."""

    best_instruction: str
    best_field_descriptions: Dict[str, str] = field(default_factory=dict)
    best_tool_routing_demos: List[Dict[str, Any]] = field(default_factory=list)
    best_extraction_demos: List[Dict[str, Any]] = field(default_factory=list)
    best_val_score: float = 0.0
    baseline_val_score: float = 0.0
    iterations: List[Dict[str, Any]] = field(default_factory=list)
    accepted_iterations: int = 0
    cost_usd_total: float = 0.0


def _serialize_record_brief(rec: Any) -> Any:
    """Convert a Pydantic record, SimpleNamespace, or dict to a compact JSON-friendly structure."""
    if rec is None or isinstance(rec, (str, int, float, bool)):
        return rec
    if isinstance(rec, BaseModel):
        return rec.model_dump(mode="json")
    if isinstance(rec, SimpleNamespace):
        return {str(k): _serialize_record_brief(v) for k, v in vars(rec).items()}
    if isinstance(rec, dict):
        return {str(k): _serialize_record_brief(v) for k, v in rec.items()}
    if isinstance(rec, (list, tuple)):
        return [_serialize_record_brief(v) for v in rec]
    return str(rec)


def _to_matcher_records(records: Sequence[Any]) -> List[Any]:
    """Convert plain dicts into SimpleNamespace attribute objects expected by RecordMatcher."""
    out: List[Any] = []
    for rec in records or []:
        if isinstance(rec, dict):
            out.append(SimpleNamespace(**rec))
        else:
            out.append(rec)
    return out


def _extract_json_object_text(raw_text: str) -> str:
    """Extract the first complete JSON object from model output, ignoring surrounding prose."""
    cleaned = str(raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    if start == -1:
        return cleaned
    try:
        _, end = json.JSONDecoder().raw_decode(cleaned, start)
        return cleaned[start:end]
    except json.JSONDecodeError:
        return cleaned[start:]


def _collect_cost_sources(*objs: Any) -> List[Any]:
    """Resolve unique cost-bearing objects (preferring client summaries over nested providers)."""
    sources: List[Any] = []
    seen: set[int] = set()
    for obj in objs:
        if obj is None:
            continue
        client = getattr(obj, "_client", None)
        if client is not None:
            if id(client) not in seen:
                seen.add(id(client))
                sources.append(client)
            continue
        prov = getattr(obj, "provider", None)
        if prov is not None:
            if id(prov) not in seen:
                seen.add(id(prov))
                sources.append(prov)
            continue
        if id(obj) not in seen:
            seen.add(id(obj))
            sources.append(obj)
    return sources


def _snapshot_cost_usd(sources: Sequence[Any]) -> float:
    """Read cumulative USD cost across resolved cost sources."""
    total = 0.0
    for src in sources:
        get_sum = getattr(src, "get_cost_summary", None)
        if callable(get_sum):
            try:
                val = (get_sum() or {}).get("cost_usd_total", 0.0)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    total += float(val)
                    continue
            except Exception as exc:
                logger.debug("Failed reading cost summary from %s: %s", src, exc)
        cum = getattr(src, "cumulative_cost", None)
        if isinstance(cum, (int, float)) and not isinstance(cum, bool):
            total += float(cum)
    return total


def _contains_forbidden_protocol_override(text: str) -> bool:
    """Return True if a rule attempts to alter immutable tool-routing protocol directives."""
    if not text:
        return False
    return any(pat.search(text) for pat in _FORBIDDEN_PROTOCOL_PATTERNS)


def _is_valid_tool_routing_demo(demo: Dict[str, Any]) -> bool:
    """Require non-empty cue/context and action/tool in tool_routing_demos."""
    cue = str(demo.get("cue") or demo.get("context") or "").strip()
    action = str(demo.get("action") or demo.get("tool") or "").strip()
    return bool(cue and action)


def _is_valid_extraction_demo(demo: Dict[str, Any]) -> bool:
    """Require non-empty input_snippet/context and non-empty record/output in extraction_demos."""
    snippet = str(demo.get("input_snippet") or demo.get("context") or "").strip()
    if not snippet:
        return False
    output = demo.get("record") if demo.get("record") is not None else demo.get("output")
    if output is None:
        return False
    if isinstance(output, str):
        return bool(output.strip())
    if isinstance(output, (dict, list)):
        return len(output) > 0
    return True


def _merge_demos(
    existing: Sequence[Dict[str, Any]],
    incoming: Sequence[Dict[str, Any]],
    max_demos: int,
) -> List[Dict[str, Any]]:
    (
        "Merge existing and incoming demos with canonical JSON deduplication and bounded tail "
        "window."
    )
    if max_demos <= 0:
        return []
    merged: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for demo in list(existing) + list(incoming):
        if not isinstance(demo, dict):
            continue
        key = json.dumps(demo, sort_keys=True, ensure_ascii=False, default=str)
        if key not in seen:
            seen.add(key)
            merged.append(dict(demo))
    return merged[-max_demos:]


def _sanitize_patch(
    patch: StudentDistillationPatch,
    config: DistillationConfig,
    *,
    allowed_fields: Optional[Sequence[str]] = None,
) -> StudentDistillationPatch:
    """Enforce compression bounds and Control-Data Flow Separation on proposed patches."""
    allowed_set = set(allowed_fields) if allowed_fields is not None else None

    clean_rules: List[str] = []
    seen_rules: set[str] = set()
    for rule in patch.global_rules_add or []:
        txt = " ".join(str(rule or "").split()).strip()
        if not txt or _contains_forbidden_protocol_override(txt):
            continue
        low = txt.lower()
        if low not in seen_rules:
            seen_rules.add(low)
            clean_rules.append(txt[:260])
        if len(clean_rules) >= max(0, config.max_patch_rules):
            break

    clean_descs: Dict[str, str] = {}
    max_desc = max(80, int(config.max_field_description_chars or 400))
    for field_name, desc in (patch.field_description_updates or {}).items():
        fname = str(field_name or "").strip()
        if not fname:
            continue
        if allowed_set is not None and fname not in allowed_set:
            continue
        d_txt = " ".join(str(desc or "").split()).strip()
        if not d_txt or _contains_forbidden_protocol_override(d_txt):
            continue
        if len(d_txt) > max_desc:
            d_txt = d_txt[: max_desc - 3].rstrip() + "..."
        clean_descs[fname] = d_txt

    clean_tool_demos: List[Dict[str, Any]] = []
    seen_tool_demos: set[str] = set()
    max_tool_demos = max(0, config.max_tool_demos)
    for demo in patch.tool_routing_demos or []:
        if not isinstance(demo, dict) or not _is_valid_tool_routing_demo(demo):
            continue
        if len(clean_tool_demos) >= max_tool_demos:
            break
        serialized = json.dumps(demo, sort_keys=True, ensure_ascii=False, default=str)
        if _contains_forbidden_protocol_override(serialized):
            continue
        if serialized not in seen_tool_demos:
            seen_tool_demos.add(serialized)
            clean_tool_demos.append(dict(demo))

    clean_ext_demos: List[Dict[str, Any]] = []
    seen_ext_demos: set[str] = set()
    max_ext_demos = max(0, config.max_extraction_demos)
    for demo in patch.extraction_demos or []:
        if not isinstance(demo, dict) or not _is_valid_extraction_demo(demo):
            continue
        if len(clean_ext_demos) >= max_ext_demos:
            break
        serialized = json.dumps(demo, sort_keys=True, ensure_ascii=False, default=str)
        if _contains_forbidden_protocol_override(serialized):
            continue
        if serialized not in seen_ext_demos:
            seen_ext_demos.add(serialized)
            clean_ext_demos.append(dict(demo))

    return StudentDistillationPatch(
        global_rules_add=clean_rules,
        field_description_updates=clean_descs,
        tool_routing_demos=clean_tool_demos,
        extraction_demos=clean_ext_demos,
        rationale=str(patch.rationale or "").strip()[:400],
    )


def _round_robin_collect(
    per_doc_items: Dict[str, List[Dict[str, Any]]],
    doc_order: Sequence[str],
    limit: int,
) -> List[Dict[str, Any]]:
    """Collect up to ``limit`` gap items fairly across documents via round-robin."""
    if limit <= 0:
        return []
    collected: List[Dict[str, Any]] = []
    idx = 0
    while len(collected) < limit:
        added_in_round = False
        for doc_id in doc_order:
            items = per_doc_items.get(doc_id)
            if items and idx < len(items):
                collected.append(items[idx])
                added_in_round = True
                if len(collected) >= limit:
                    break
        if not added_in_round:
            break
        idx += 1
    return collected


def compute_contrastive_diff(
    teacher_records_by_doc: Dict[str, List[Any]],
    student_records_by_doc: Dict[str, List[Any]],
    gt_records_by_doc: Dict[str, List[Any]],
    matcher: Any,
    *,
    teacher_tools_by_doc: Optional[Mapping[str, Sequence[str]]] = None,
    student_tools_by_doc: Optional[Mapping[str, Sequence[str]]] = None,
    max_gaps_per_class: int = 25,
) -> ContrastiveGapReport:
    """Compute structured `Teacher_OK & Student_FAIL` diffs across tool, row, and field levels."""
    all_docs = list(
        dict.fromkeys(list(gt_records_by_doc.keys()) or list(teacher_records_by_doc.keys()))
    )
    tool_gaps: List[Dict[str, Any]] = []
    row_gaps_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    field_gaps_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    field_gap_counts: Dict[str, int] = {}
    teacher_win_docs = 0

    for doc_id in all_docs:
        gts = _to_matcher_records(gt_records_by_doc.get(doc_id, []) or [])
        t_preds = _to_matcher_records(teacher_records_by_doc.get(doc_id, []) or [])
        s_preds = _to_matcher_records(student_records_by_doc.get(doc_id, []) or [])

        t_rep = matcher.get_detailed_report(t_preds, gts, include_diagnostics=False)
        s_rep = matcher.get_detailed_report(s_preds, gts, include_diagnostics=False)
        t_f1 = float(t_rep.get("f1", 0.0) or 0.0)
        s_f1 = float(s_rep.get("f1", 0.0) or 0.0)

        if t_f1 > s_f1 + 1e-6:
            teacher_win_docs += 1

        # 1. Tool gaps: Teacher called a tool/visual that Student missed when Teacher beat Student
        t_tools = list(dict.fromkeys((teacher_tools_by_doc or {}).get(doc_id, []) or []))
        s_tools_set = set((student_tools_by_doc or {}).get(doc_id, []) or [])
        missed_tools = [t for t in t_tools if t not in s_tools_set]
        if missed_tools and t_f1 > s_f1 + 1e-6 and len(tool_gaps) < max_gaps_per_class:
            tool_gaps.append(
                {
                    "doc_id": doc_id,
                    "missed_tools": missed_tools,
                    "teacher_f1": round(t_f1, 4),
                    "student_f1": round(s_f1, 4),
                }
            )

        # Index pair results by gt_index
        t_pairs = t_rep.get("pair_results") or []
        s_pairs = s_rep.get("pair_results") or []
        t_by_gt: Dict[int, Dict[str, Any]] = {}
        for p in t_pairs:
            gi = p.get("gt_index")
            if gi is not None:
                t_by_gt[int(gi)] = p

        s_by_gt: Dict[int, Dict[str, Any]] = {}
        for p in s_pairs:
            gi = p.get("gt_index")
            if gi is not None:
                s_by_gt[int(gi)] = p

        # 2. Row gaps: GT matched cleanly (tp) or partially (field_mismatch with >=1 matched field)
        #    by Teacher, but missed completely (fn) by Student.
        doc_row_gaps: List[Dict[str, Any]] = []
        for gt_idx, t_pair in t_by_gt.items():
            t_status = t_pair.get("status")
            matched_fields = list(t_pair.get("matched_fields") or [])
            teacher_has_signal = t_status == "tp" or (
                t_status == "field_mismatch" and len(matched_fields) > 0
            )
            s_pair = s_by_gt.get(gt_idx)
            s_status = s_pair.get("status") if s_pair else "fn"
            if teacher_has_signal and s_status == "fn":
                doc_row_gaps.append(
                    {
                        "doc_id": doc_id,
                        "kind": "missed_tp",
                        "gt_index": gt_idx,
                        "teacher_status": t_status,
                        "matched_fields": matched_fields,
                        "mismatched_fields": _serialize_record_brief(
                            t_pair.get("mismatched_fields") or {}
                        ),
                        "gold": _serialize_record_brief(t_pair.get("gold")),
                        "teacher_pred": _serialize_record_brief(t_pair.get("pred")),
                    }
                )

        # Extra FP rows produced by Student when Teacher had fewer FPs (cap at excess count)
        s_fp_count = sum(1 for p in s_pairs if p.get("status") == "fp")
        t_fp_count = sum(1 for p in t_pairs if p.get("status") == "fp")
        excess_fp = s_fp_count - t_fp_count
        if excess_fp > 0:
            added_fp = 0
            for p in s_pairs:
                if p.get("status") == "fp":
                    doc_row_gaps.append(
                        {
                            "doc_id": doc_id,
                            "kind": "extra_fp",
                            "student_pred": _serialize_record_brief(p.get("pred")),
                        }
                    )
                    added_fp += 1
                    if added_fp >= excess_fp:
                        break
        if doc_row_gaps:
            row_gaps_by_doc[doc_id] = doc_row_gaps

        # 3. Field gaps: same gt_index matched by both, Teacher matched field `f`, Student did not
        doc_field_gaps: List[Dict[str, Any]] = []
        for gt_idx, t_pair in t_by_gt.items():
            s_pair = s_by_gt.get(gt_idx)
            if not s_pair or s_pair.get("status") == "fn":
                continue
            t_matched = set(t_pair.get("matched_fields") or [])
            s_matched = set(s_pair.get("matched_fields") or [])
            t_pred_dict = _serialize_record_brief(t_pair.get("pred")) or {}
            s_pred_dict = _serialize_record_brief(s_pair.get("pred")) or {}
            gold_dict = _serialize_record_brief(t_pair.get("gold")) or {}
            for fname in sorted(t_matched - s_matched):
                field_gap_counts[fname] = field_gap_counts.get(fname, 0) + 1
                doc_field_gaps.append(
                    {
                        "doc_id": doc_id,
                        "field": fname,
                        "student_value": s_pred_dict.get(fname)
                        if isinstance(s_pred_dict, dict)
                        else None,
                        "teacher_value": t_pred_dict.get(fname)
                        if isinstance(t_pred_dict, dict)
                        else None,
                        "gold_value": gold_dict.get(fname) if isinstance(gold_dict, dict) else None,
                    }
                )
        if doc_field_gaps:
            field_gaps_by_doc[doc_id] = doc_field_gaps

    row_gaps = _round_robin_collect(row_gaps_by_doc, all_docs, max_gaps_per_class)
    field_gaps = _round_robin_collect(field_gaps_by_doc, all_docs, max_gaps_per_class)

    return ContrastiveGapReport(
        tool_gaps=tool_gaps,
        row_gaps=row_gaps,
        field_gaps=field_gaps,
        summary_stats={
            "docs_compared": len(all_docs),
            "teacher_wins_docs": teacher_win_docs,
            "tool_gap_count": len(tool_gaps),
            "row_gap_count": len(row_gaps),
            "field_gap_count": sum(field_gap_counts.values()),
            "per_field_gap_counts": field_gap_counts,
        },
    )


def _extract_example_records(example: Any) -> List[Any]:
    """Extract gold records list from a DSPy Example."""
    extracted = getattr(example, "extracted_data", None)
    if extracted is None and isinstance(example, dict):
        extracted = example.get("extracted_data")
    if extracted is None:
        return []
    recs = getattr(extracted, "records", None)
    if isinstance(recs, list):
        return list(recs)
    if isinstance(extracted, dict) and isinstance(extracted.get("records"), list):
        return list(extracted["records"])
    return []


def _extract_prediction_records(prediction: Any) -> List[Any]:
    """Extract predicted records list from a DSPy Prediction or container object."""
    if prediction is None:
        return []
    extracted = getattr(prediction, "extracted_data", prediction)
    recs = getattr(extracted, "records", None)
    if isinstance(recs, list):
        return list(recs)
    if isinstance(extracted, dict) and isinstance(extracted.get("records"), list):
        return list(extracted["records"])
    if isinstance(prediction, list):
        return list(prediction)
    return []


def _example_doc_id(example: Any, fallback_idx: int) -> str:
    """Resolve doc_id from example metadata or <!-- document_id: ... --> header."""
    for attr in ("doc_id", "pdf_id", "filename", "id"):
        val = getattr(example, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    doc_text = str(getattr(example, "document_text", "") or "")
    m = re.search(r"<!--\s*document_id:\s*([^\r\n>]+?)\s*-->", doc_text)
    if m:
        return m.group(1).strip()
    return f"doc_{fallback_idx}"


def _read_agent_instruction(agent: Any) -> str:
    """Read current task instruction from UniversalExtractor or custom agent."""
    try:
        prog = getattr(agent, "prog", None)
        predict = getattr(prog, "predict", None)
        sig = getattr(predict, "signature", None)
        instr = getattr(sig, "instructions", None)
        if isinstance(instr, str) and instr:
            return instr
    except Exception as exc:
        logger.debug("Failed reading agent signature instruction: %s", exc)
    sig_cls = getattr(agent, "signature_class", None)
    doc = getattr(sig_cls, "__doc__", None)
    return str(doc or "")


def _write_agent_state(
    agent: Any,
    *,
    instruction: str,
    field_descriptions: Dict[str, str],
    tool_routing_demos: List[Dict[str, Any]],
    extraction_demos: List[Dict[str, Any]],
    distillation_metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Update a cloned agent in-place with distilled instruction, field descriptions, and demos."""
    try:
        prog = getattr(agent, "prog", None)
        predict = getattr(prog, "predict", None)
        sig = getattr(predict, "signature", None)
        if predict is not None and sig is not None:
            if hasattr(sig, "with_instructions"):
                predict.signature = sig.with_instructions(instruction)
            else:
                sig.instructions = instruction
    except Exception as exc:
        logger.debug(f"Could not update agent signature instruction: {exc}")

    if hasattr(agent, "distilled_field_descriptions"):
        agent.distilled_field_descriptions = dict(field_descriptions)
    if hasattr(agent, "tool_routing_demos"):
        agent.tool_routing_demos = [dict(d) for d in tool_routing_demos]
    if hasattr(agent, "extraction_demos"):
        agent.extraction_demos = [dict(d) for d in extraction_demos]
    if hasattr(agent, "distillation_metadata") and distillation_metadata is not None:
        agent.distillation_metadata = dict(distillation_metadata)
    if hasattr(agent, "_graph"):
        agent._graph = None
    return agent


def _clone_agent(agent: Any) -> Any:
    """Clone an agent safely without deep-copying non-picklable locks/clients."""
    try:
        if hasattr(agent, "deepcopy"):
            cloned = agent.deepcopy()
        else:
            cloned = copy.copy(agent)
    except Exception:
        cloned = copy.copy(agent)
    for attr in ("_client", "_chat_model", "_schema_config"):
        if hasattr(agent, attr):
            try:
                setattr(cloned, attr, getattr(agent, attr))
            except Exception as exc:
                logger.debug("Failed copying attribute %s onto cloned agent: %s", attr, exc)
    for meta_attr in (
        "tool_routing_demos",
        "extraction_demos",
        "distilled_field_descriptions",
        "distillation_metadata",
        "signature_class",
        "_ingestion_dir",
        "_config_path",
        "_pdf_dir",
        "_dataset",
        "_dataset_root",
    ):
        if hasattr(agent, meta_attr):
            try:
                setattr(cloned, meta_attr, copy.deepcopy(getattr(agent, meta_attr)))
            except Exception:
                setattr(cloned, meta_attr, getattr(agent, meta_attr))
    if hasattr(cloned, "_graph"):
        cloned._graph = None
    return cloned


def _merge_instruction_rules(
    base_instruction: str,
    rules_add: Sequence[str],
    *,
    max_total_rules: int = 12,
) -> str:
    """Append concise non-redundant error-driven rules under a bounded section."""
    clean_new = [r.strip() for r in rules_add if isinstance(r, str) and r.strip()]
    if not clean_new:
        return base_instruction

    marker = "\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n"
    if marker in base_instruction:
        head, tail = base_instruction.split(marker, 1)
        existing = [
            ln.lstrip("- ").strip() for ln in tail.splitlines() if ln.strip().startswith("-")
        ]
    else:
        head = base_instruction.rstrip()
        existing = []

    seen = {r.lower() for r in existing}
    merged = list(existing)
    for r in clean_new:
        if r.lower() not in seen:
            seen.add(r.lower())
            merged.append(r)
    merged = merged[-max_total_rules:]
    bullets = "\n".join(f"- {r}" for r in merged)
    return f"{head}{marker}{bullets}".strip()


def _compute_schema_content_hash(schema_config: Any) -> Optional[str]:
    (
        "Hash both structural schema and field descriptions/constraints for Teacher cache "
        "invalidation."
    )
    if schema_config is None:
        return None
    payload: Dict[str, Any] = {}
    if hasattr(schema_config, "get_schema_hash"):
        try:
            payload["structural_hash"] = schema_config.get_schema_hash()
        except Exception as exc:
            logger.debug("Failed computing structural schema hash: %s", exc)
    fields_map: Dict[str, Any] = {}
    for fname, spec in sorted((getattr(schema_config, "fields", None) or {}).items()):
        fields_map[str(fname)] = {
            "description": getattr(spec, "description", None),
            "choices": getattr(spec, "choices", None),
            "default": getattr(spec, "default", None),
            "pattern": getattr(spec, "pattern", None),
            "min_value": getattr(spec, "min_value", None),
            "max_value": getattr(spec, "max_value", None),
            "format": getattr(spec, "format", None),
        }
    payload["fields"] = fields_map
    payload["judge_field_descriptions"] = getattr(schema_config, "judge_field_descriptions", None)
    payload["unit_pairs"] = getattr(schema_config, "unit_pairs", None)
    payload["dedup_key_fields"] = getattr(schema_config, "dedup_key_fields", None)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _describe_teacher_identity(teacher_agent: Any) -> Dict[str, Any]:
    """Build a deterministic identity dict for teacher_agent (or oracle mode)."""
    if teacher_agent is None:
        return {"mode": "oracle"}
    ident: Dict[str, Any] = {
        "mode": "teacher_agent",
        "class": type(teacher_agent).__qualname__,
    }
    instr = _read_agent_instruction(teacher_agent)
    if instr:
        ident["instruction_sha256"] = hashlib.sha256(instr.encode("utf-8")).hexdigest()[:16]
    for container_name, obj in (
        ("agent", teacher_agent),
        ("client", getattr(teacher_agent, "_client", None)),
        ("client_cfg", getattr(getattr(teacher_agent, "_client", None), "config", None)),
        ("chat_model", getattr(teacher_agent, "_chat_model", None)),
    ):
        if obj is None:
            continue
        for attr in ("provider", "model", "model_name"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val.strip():
                ident[f"{container_name}_{attr}"] = val.strip()
    return ident


class ErrorDrivenDistiller:
    """Replaces blind MIPROv2 search with a 3-5 step contrastive Teacher->Student distiller."""

    def __init__(
        self,
        *,
        metric: Any,
        teacher_agent: Optional[Any] = None,
        proposer_fn: Optional[
            Callable[[ContrastiveGapReport, str, Dict[str, str]], StudentDistillationPatch]
        ] = None,
        proposer_lm: Optional[Any] = None,
        config: Optional[DistillationConfig] = None,
        schema_config: Optional[Any] = None,
        artifacts_dir: Optional[Path] = None,
        cancel_event: Optional[Any] = None,
    ) -> None:
        self.metric = metric
        self.teacher_agent = teacher_agent
        self.proposer_fn = proposer_fn
        self.proposer_lm = proposer_lm
        self.config = config or DistillationConfig()
        self.schema_config = schema_config
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        self.cancel_event = cancel_event

    def _is_cancelled(self, cancel_event: Optional[Any] = None) -> bool:
        ev = cancel_event if cancel_event is not None else self.cancel_event
        return ev is not None and bool(ev.is_set())

    def _default_proposer(
        self,
        gaps: ContrastiveGapReport,
        current_instruction: str,
        current_descriptions: Dict[str, str],
        *,
        rejected_history: Optional[Sequence[Dict[str, Any]]] = None,
        retry_attempt: int = 0,
    ) -> StudentDistillationPatch:
        (
            "Synthesize a compact StudentDistillationPatch using proposer_lm when proposer_fn is "
            "unset."
        )
        if self.proposer_lm is None:
            return StudentDistillationPatch()

        marker = "\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n"
        if marker in current_instruction:
            head, tail = current_instruction.split(marker, 1)
            if len(head) > 1200:
                instr_excerpt = f"{head[:1200]}\n...[truncated]...{marker}{tail}"
            else:
                instr_excerpt = current_instruction
        else:
            instr_excerpt = current_instruction[:1200]

        rejected_block = ""
        if rejected_history or retry_attempt > 0:
            recent_rejections = list(rejected_history or [])[-5:]
            rejected_block = (
                "\n"
                "\n"
                f"Retry attempt #{retry_attempt + 1}. Previous patch attempts failed validation or "
                "were rejected "
                "(do NOT repeat them; propose a materially different strategy):\n"
                f"{json.dumps(recent_rejections, ensure_ascii=False, indent=2)}"
            )

        prompt = (
            "You are distilling compact error-"
            "driven rules from a strong Teacher model to a Student extractor.\n"
            "Inspect ONLY the contrastive gaps where Teacher succeeded and Student failed below.\n"
            "STRICT CONSTRAINTS:\n"
            "- NEVER modify or override `finalize_evidence`, `VISUAL PARSING POLICY`, or `DOMAIN "
            "EXTRACTION TOOLS`.\n"
            f"- Propose at most {self.config.max_patch_rules} short general rules in `global_rules_"
            "add`.\n"
            "- When updating a field in `field_description_updates`, PRESERVE all existing rules, "
            "units, "
            "constraints, and formats from `Current field descriptions` for that field (append or "
            "refine "
            "rather than deleting existing rules). Only include fields that need updates.\n"
            f"- Keep any `field_description_updates` <= {self.config.max_field_description_chars} "
            "chars per field.\n"
            f"- Propose at most {self.config.max_tool_demos} compact `tool_routing_demos` "
            "(dicts with keys `cue`, `action`, `rationale`) and at most "
            f"{self.config.max_extraction_demos} `extraction_demos` (dicts with `input_snippet`, "
            "`record`).\n"
            "Return ONLY valid JSON matching schema: "
            "{global_rules_add, field_description_updates, tool_routing_demos, extraction_demos, "
            "rationale}.\n"
            "\n"
            "Current field descriptions:\n"
            f"{json.dumps(current_descriptions, ensure_ascii=False)}\n"
            "\n"
            f"Contrastive gaps:\n{gaps.model_dump_json(indent=2)}\n\n"
            f"Current instruction:\n{instr_excerpt}"
            f"{rejected_block}"
        )
        raw_out = self.proposer_lm([{"role": "user", "content": prompt}])
        if isinstance(raw_out, list):
            raw_text = str(raw_out[0]) if raw_out else "{}"
        else:
            raw_text = str(getattr(raw_out, "content", raw_out) or "{}")
        json_text = _extract_json_object_text(raw_text)
        return StudentDistillationPatch.model_validate_json(json_text)

    def _evaluate_split(
        self,
        agent: Any,
        dataset: Sequence[Any],
        *,
        cancel_event: Optional[Any] = None,
    ) -> tuple[float, float, Dict[str, float], Dict[str, List[Any]], Dict[str, List[str]]]:
        (
            "Run agent over a dataset split and compute aggregate F1, strict F1, per-field F1, "
            "predictions, tools."
        )
        scores: List[float] = []
        strict_scores: List[float] = []
        fc_sum: Dict[str, float] = {}
        ft_sum: Dict[str, float] = {}
        preds_by_doc: Dict[str, List[Any]] = {}
        tools_by_doc: Dict[str, List[str]] = {}

        matcher = getattr(self.metric, "matcher", None)
        for idx, example in enumerate(dataset):
            if self._is_cancelled(cancel_event):
                logger.info("Cancellation event set during distiller split evaluation.")
                break
            doc_id = _example_doc_id(example, idx)
            doc_text = str(getattr(example, "document_text", "") or "")
            failed = False
            prediction: Any = None
            try:
                prediction = agent(document_text=doc_text)
            except Exception as exc:
                logger.warning(f"Distiller evaluation error on {doc_id}: {exc}")
                preds_by_doc[doc_id] = []
                scores.append(0.0)
                strict_scores.append(0.0)
                failed = True
                if matcher is None:
                    continue

            if not failed:
                pred_recs = _extract_prediction_records(prediction)
                preds_by_doc[doc_id] = pred_recs
                used_tools = getattr(prediction, "used_tools", None)
                if isinstance(used_tools, (list, tuple)):
                    tools_by_doc[doc_id] = [str(t) for t in used_tools]
            else:
                pred_recs = []

            if matcher is not None:
                gt_recs = _extract_example_records(example)
                rep = matcher.get_detailed_report(
                    _to_matcher_records(pred_recs),
                    _to_matcher_records(gt_recs),
                    include_diagnostics=False,
                )
                if not failed:
                    raw_f1 = rep.get("f1")
                    doc_f1 = float(raw_f1) if raw_f1 is not None else 0.0
                    raw_strict = rep.get("strict_f1")
                    doc_strict_f1 = float(raw_strict) if raw_strict is not None else doc_f1
                    scores.append(doc_f1)
                    strict_scores.append(doc_strict_f1)
                    for f_name, corr in (rep.get("field_correct") or {}).items():
                        fc_sum[f_name] = fc_sum.get(f_name, 0.0) + float(corr)
                for f_name, tot in (rep.get("field_total") or {}).items():
                    ft_sum[f_name] = ft_sum.get(f_name, 0.0) + float(tot)
            else:
                try:
                    sc = float(self.metric(example, prediction))
                except Exception:
                    sc = 0.0
                scores.append(sc)
                strict_scores.append(sc)

        avg_score = sum(scores) / len(scores) if scores else 0.0
        avg_strict_score = sum(strict_scores) / len(strict_scores) if strict_scores else 0.0
        per_field = {
            f: (fc_sum.get(f, 0.0) / ft_sum[f] if ft_sum.get(f, 0.0) > 0 else 1.0)
            for f in ft_sum
        }
        return avg_score, avg_strict_score, per_field, preds_by_doc, tools_by_doc

    def _build_teacher_cache_key(
        self,
        trainset: Sequence[Any],
        *,
        instruction_hash: Optional[str] = None,
    ) -> str:
        """Compute deterministic cache key for teacher_traces.json invalidation."""
        doc_entries: List[List[Optional[str]]] = []
        is_oracle = self.teacher_agent is None
        for idx, ex in enumerate(trainset):
            doc_id = _example_doc_id(ex, idx)
            doc_text = str(getattr(ex, "document_text", "") or "")
            text_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            gt_hash: Optional[str] = None
            if is_oracle:
                gt_recs = [_serialize_record_brief(r) for r in _extract_example_records(ex)]
                gt_hash = hashlib.sha256(
                    json.dumps(gt_recs, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:16]
            doc_entries.append([doc_id, text_hash, gt_hash])

        key_payload = {
            "teacher": _describe_teacher_identity(self.teacher_agent),
            "schema_content_hash": _compute_schema_content_hash(self.schema_config),
            "instruction_hash": instruction_hash,
            "trainset": doc_entries,
        }
        return hashlib.sha256(
            json.dumps(key_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:24]

    def _collect_teacher_traces(
        self,
        trainset: Sequence[Any],
        student_baseline_preds: Dict[str, List[Any]],
        student_baseline_tools: Dict[str, List[str]],
        *,
        instruction_hash: Optional[str] = None,
        cancel_event: Optional[Any] = None,
    ) -> tuple[Dict[str, List[Any]], Dict[str, List[str]]]:
        (
            "Collect Teacher traces once on trainset (reusing teacher_traces.json cache when "
            "enabled)."
        )
        cache_path = (
            self.artifacts_dir / "teacher_traces.json"
            if self.artifacts_dir is not None
            else None
        )
        cache_key = self._build_teacher_cache_key(trainset, instruction_hash=instruction_hash)
        if (
            self.config.cache_teacher_traces
            and cache_path is not None
            and cache_path.exists()
        ):
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("cache_key") == cache_key:
                    return dict(raw.get("records_by_doc") or {}), dict(
                        raw.get("tools_by_doc") or {}
                    )
                logger.info(f"Teacher trace cache invalidated ({cache_path}): cache_key mismatch.")
            except Exception as exc:
                logger.warning(f"Failed to read cached teacher traces {cache_path}: {exc}")

        failed_docs: set[str] = set()
        cancelled = self._is_cancelled(cancel_event)
        if cancelled:
            logger.info("Cancellation event set before teacher trace collection.")
            return {}, {}
        if self.teacher_agent is None:
            # Fallback to GT oracle records if no explicit Teacher agent was provided
            teacher_recs = {
                _example_doc_id(ex, i): [
                    _serialize_record_brief(r) for r in _extract_example_records(ex)
                ]
                for i, ex in enumerate(trainset)
            }
            teacher_tools: Dict[str, List[str]] = {}
        else:
            teacher_recs = {}
            teacher_tools = {}
            for idx, ex in enumerate(trainset):
                if self._is_cancelled(cancel_event):
                    logger.info("Cancellation event set during teacher trace collection.")
                    cancelled = True
                    break
                doc_id = _example_doc_id(ex, idx)
                doc_text = str(getattr(ex, "document_text", "") or "")
                try:
                    pred = self.teacher_agent(document_text=doc_text)
                    teacher_recs[doc_id] = [
                        _serialize_record_brief(r) for r in _extract_prediction_records(pred)
                    ]
                    used = getattr(pred, "used_tools", None)
                    if isinstance(used, (list, tuple)):
                        teacher_tools[doc_id] = [str(t) for t in used]
                except Exception as exc:
                    logger.warning(f"Teacher run failed on train doc {doc_id}: {exc}")
                    failed_docs.add(doc_id)
                    teacher_recs[doc_id] = [
                        _serialize_record_brief(r)
                        for r in (student_baseline_preds.get(doc_id) or [])
                    ]
                    teacher_tools[doc_id] = [
                        str(t) for t in (student_baseline_tools.get(doc_id) or [])
                    ]

        if self.config.cache_teacher_traces and cache_path is not None and not cancelled:
            if failed_docs:
                logger.warning(
                    f"Skipping teacher_traces.json write due to {len(failed_docs)} failed teacher "
                    "doc(s): "
                    f"{sorted(failed_docs)}"
                )
                if cache_path.exists():
                    try:
                        cache_path.unlink()
                    except Exception as exc:
                        logger.debug(
                            "Failed removing stale teacher trace cache %s: %s", cache_path, exc
                        )
            else:
                atomic_write_json(
                    cache_path,
                    {
                        "cache_key": cache_key,
                        "records_by_doc": teacher_recs,
                        "tools_by_doc": teacher_tools,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
        return teacher_recs, teacher_tools

    def distill(
        self,
        *,
        student_agent: Any,
        trainset: Sequence[Any],
        valset: Sequence[Any],
        cancel_event: Optional[Any] = None,
    ) -> tuple[Any, DistillationResult]:
        """Run error-driven Teacher->Student distillation with Pareto validation gating."""
        matcher = getattr(self.metric, "matcher", None)
        cost_sources = _collect_cost_sources(
            student_agent,
            self.teacher_agent,
            self.proposer_lm,
            getattr(matcher, "student_llm", None),
        )
        cost_before = _snapshot_cost_usd(cost_sources)
        allowed_fields = (
            list(getattr(self.schema_config, "fields", {}).keys())
            if self.schema_config is not None
            else None
        )

        best_instruction = _read_agent_instruction(student_agent)
        prev_dist_meta = getattr(student_agent, "distillation_metadata", None)
        if isinstance(prev_dist_meta, dict) and prev_dist_meta.get("base_instruction_hash"):
            base_instruction_hash: Optional[str] = str(prev_dist_meta["base_instruction_hash"])
        else:
            dist_marker = "\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n"
            raw_base_instr = (
                best_instruction.split(dist_marker, 1)[0]
                if dist_marker in best_instruction
                else best_instruction
            )
            base_instruction_hash = (
                hashlib.sha256(raw_base_instr.strip().encode("utf-8")).hexdigest()[:12]
                if raw_base_instr.strip()
                else None
            )

        schema_descriptions_ctx: Dict[str, str] = {}
        if self.schema_config is not None:
            for fname, spec in getattr(self.schema_config, "fields", {}).items():
                if getattr(spec, "description", None):
                    schema_descriptions_ctx[fname] = str(spec.description)
        raw_best_descs = getattr(student_agent, "distilled_field_descriptions", None)
        best_descriptions: Dict[str, str] = (
            {
                str(k): str(v)
                for k, v in raw_best_descs.items()
                if str(k).strip() and str(v).strip()
            }
            if isinstance(raw_best_descs, dict)
            else {}
        )
        raw_tool_demos = getattr(student_agent, "tool_routing_demos", None)
        best_tool_demos: List[Dict[str, Any]] = (
            [dict(d) for d in raw_tool_demos if isinstance(d, dict)]
            if isinstance(raw_tool_demos, list)
            else []
        )
        raw_ext_demos = getattr(student_agent, "extraction_demos", None)
        best_ext_demos: List[Dict[str, Any]] = (
            [dict(d) for d in raw_ext_demos if isinstance(d, dict)]
            if isinstance(raw_ext_demos, list)
            else []
        )

        # Iteration 0: Baseline Student evaluation on valset & trainset
        (
            best_val_score,
            best_strict_score,
            best_val_fields,
            _,
            _,
        ) = self._evaluate_split(student_agent, valset, cancel_event=cancel_event)
        baseline_val_score = best_val_score
        baseline_strict_score = best_strict_score
        best_agent = _clone_agent(student_agent)

        gt_train_by_doc = {
            _example_doc_id(ex, i): _extract_example_records(ex)
            for i, ex in enumerate(trainset)
        }
        train_preds: Dict[str, List[Any]] = {}
        train_tools: Dict[str, List[str]] = {}
        teacher_train_recs: Dict[str, List[Any]] = {}
        teacher_train_tools: Dict[str, List[str]] = {}
        if not self._is_cancelled(cancel_event):
            _, _, _, train_preds, train_tools = self._evaluate_split(
                best_agent, trainset, cancel_event=cancel_event
            )
        if not self._is_cancelled(cancel_event):
            teacher_train_recs, teacher_train_tools = self._collect_teacher_traces(
                trainset,
                train_preds,
                train_tools,
                instruction_hash=base_instruction_hash,
                cancel_event=cancel_event,
            )

        iterations_log: List[Dict[str, Any]] = []
        accepted_count = 0
        last_iter_accepted = False
        cached_gaps: Optional[ContrastiveGapReport] = None
        rejected_attempts: List[Dict[str, Any]] = []

        for it in range(1, max(1, self.config.max_iterations) + 1):
            if self._is_cancelled(cancel_event):
                logger.info(f"Distiller cancelled before iteration {it}; returning best_agent.")
                break
            if it > 1 and last_iter_accepted:
                _, _, _, train_preds, train_tools = self._evaluate_split(
                    best_agent, trainset, cancel_event=cancel_event
                )
                if self._is_cancelled(cancel_event):
                    logger.info(
                        f"Distiller cancelled during trainset eval at iteration {it}; returning "
                        "best_agent."
                    )
                    break
                cached_gaps = None

            if cached_gaps is None:
                if matcher is None:
                    cached_gaps = ContrastiveGapReport()
                else:
                    cached_gaps = compute_contrastive_diff(
                        teacher_train_recs,
                        train_preds,
                        gt_train_by_doc,
                        matcher,
                        teacher_tools_by_doc=teacher_train_tools,
                        student_tools_by_doc=train_tools,
                    )
            gaps = cached_gaps

            if not gaps.tool_gaps and not gaps.row_gaps and not gaps.field_gaps:
                logger.info(
                    f"Distiller converged cleanly at iteration {it}: 0 contrastive gaps remaining."
                )
                iterations_log.append(
                    {
                        "iteration": it,
                        "accepted": False,
                        "reason": "converged_zero_gaps",
                        "val_score": best_val_score,
                    }
                )
                break

            try:
                proposer_descs = {**schema_descriptions_ctx, **best_descriptions}
                if self.proposer_fn is not None:
                    raw_patch = self.proposer_fn(gaps, best_instruction, proposer_descs)
                else:
                    raw_patch = self._default_proposer(
                        gaps,
                        best_instruction,
                        proposer_descs,
                        rejected_history=rejected_attempts,
                        retry_attempt=len(rejected_attempts),
                    )
            except Exception as exc:
                logger.warning(f"Distiller proposer failed at iteration {it}: {exc}")
                last_iter_accepted = False
                rejected_attempts.append({"iteration": it, "reason": f"proposer_error: {exc}"})
                iterations_log.append(
                    {
                        "iteration": it,
                        "gap_stats": gaps.summary_stats,
                        "accepted": False,
                        "reason": f"proposer_error: {exc}",
                        "val_score": best_val_score,
                    }
                )
                continue

            if self._is_cancelled(cancel_event):
                logger.info(
                    f"Distiller cancelled after proposer at iteration {it}; returning best_agent."
                )
                break

            patch = _sanitize_patch(raw_patch, self.config, allowed_fields=allowed_fields)
            if (
                not patch.global_rules_add
                and not patch.field_description_updates
                and not patch.tool_routing_demos
                and not patch.extraction_demos
            ):
                last_iter_accepted = False
                rejected_attempts.append(
                    {
                        "iteration": it,
                        "reason": "empty_or_rejected_patch",
                        "rationale": str(getattr(raw_patch, "rationale", "") or "")[:160],
                    }
                )
                iterations_log.append(
                    {
                        "iteration": it,
                        "accepted": False,
                        "reason": "empty_or_rejected_patch",
                        "val_score": best_val_score,
                    }
                )
                continue

            cand_instruction = _merge_instruction_rules(best_instruction, patch.global_rules_add)
            cand_descriptions = dict(best_descriptions)
            cand_descriptions.update(patch.field_description_updates)
            cand_tool_demos = _merge_demos(
                best_tool_demos, patch.tool_routing_demos, self.config.max_tool_demos
            )
            cand_ext_demos = _merge_demos(
                best_ext_demos, patch.extraction_demos, self.config.max_extraction_demos
            )

            cand_agent = _clone_agent(best_agent)
            _write_agent_state(
                cand_agent,
                instruction=cand_instruction,
                field_descriptions=cand_descriptions,
                tool_routing_demos=cand_tool_demos,
                extraction_demos=cand_ext_demos,
            )
            if self._is_cancelled(cancel_event):
                logger.info(
                    f"Distiller cancelled before candidate eval at iteration {it}; returning best_"
                    "agent."
                )
                break
            cand_val_score, cand_strict_score, cand_val_fields, _, _ = self._evaluate_split(
                cand_agent, valset, cancel_event=cancel_event
            )
            if self._is_cancelled(cancel_event):
                logger.info(
                    f"Distiller cancelled during candidate eval at iteration {it}; "
                    "discarding partial evaluation and returning best_agent."
                )
                break

            catastrophic_drop = any(
                (b_score - cand_val_fields.get(fname, 0.0))
                > self.config.pareto_field_regression_tolerance
                for fname, b_score in best_val_fields.items()
            )
            raw_strict_tol = getattr(self.config, "strict_regression_tolerance", None)
            strict_tol = max(
                0.0,
                float(0.02 if raw_strict_tol is None else raw_strict_tol),
            )
            strict_regressed = cand_strict_score < (best_strict_score - strict_tol - 1e-9)
            accepted = (
                cand_val_score >= best_val_score + self.config.min_improvement
                and not catastrophic_drop
                and not strict_regressed
            )

            iter_entry = {
                "iteration": it,
                "gap_stats": gaps.summary_stats,
                "candidate_val_score": round(cand_val_score, 6),
                "best_val_score_before": round(best_val_score, 6),
                "candidate_strict_score": round(cand_strict_score, 6),
                "best_strict_score_before": round(best_strict_score, 6),
                "catastrophic_field_drop": catastrophic_drop,
                "strict_regressed": strict_regressed,
                "accepted": accepted,
                "patch_rationale": patch.rationale,
            }
            iterations_log.append(iter_entry)

            if accepted:
                accepted_count += 1
                last_iter_accepted = True
                cached_gaps = None
                best_val_score = cand_val_score
                best_strict_score = cand_strict_score
                best_val_fields = cand_val_fields
                best_instruction = cand_instruction
                best_descriptions = cand_descriptions
                best_tool_demos = cand_tool_demos
                best_ext_demos = cand_ext_demos
                best_agent = cand_agent
                logger.info(
                    f"Distiller iter {it}: ACCEPTED (val {iter_entry['best_val_score_before']:.4f} "
                    f"-> {best_val_score:.4f})"
                )
            else:
                last_iter_accepted = False
                rejected_attempts.append(
                    {
                        "iteration": it,
                        "reason": "rolled_back",
                        "candidate_val_score": round(cand_val_score, 6),
                        "best_val_score": round(best_val_score, 6),
                        "catastrophic_field_drop": catastrophic_drop,
                        "strict_regressed": strict_regressed,
                        "global_rules_add": patch.global_rules_add,
                        "field_description_updates": list(patch.field_description_updates.keys()),
                        "rationale": patch.rationale,
                    }
                )
                logger.info(
                    f"Distiller iter {it}: ROLLED BACK (cand={cand_val_score:.4f}, "
                    f"strict={cand_strict_score:.4f}, best={best_val_score:.4f}, "
                    f"catastrophic={catastrophic_drop}, strict_regressed={strict_regressed})"
                )

        cost_after = _snapshot_cost_usd(cost_sources)
        cost_usd_total = round(max(0.0, cost_after - cost_before), 8)

        dist_meta = {
            "optimizer": "distill",
            "baseline_val_score": round(baseline_val_score, 6),
            "best_val_score": round(best_val_score, 6),
            "baseline_strict_score": round(baseline_strict_score, 6),
            "best_strict_score": round(best_strict_score, 6),
            "accepted_iterations": accepted_count,
            "total_iterations": len(iterations_log),
            "cost_usd_total": cost_usd_total,
            "base_instruction_hash": base_instruction_hash,
        }
        if accepted_count > 0:
            _write_agent_state(
                best_agent,
                instruction=best_instruction,
                field_descriptions=best_descriptions,
                tool_routing_demos=best_tool_demos,
                extraction_demos=best_ext_demos,
                distillation_metadata=dist_meta,
            )

        # Persist distilled_schema.yaml with frozen structural schema_hash guard
        if self.artifacts_dir is not None:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            if self.schema_config is not None:
                base_hash = self.schema_config.get_schema_hash()
                distilled_schema = copy.deepcopy(self.schema_config)
                for fname, desc in best_descriptions.items():
                    if fname in distilled_schema.fields:
                        distilled_schema.fields[fname].description = desc
                if distilled_schema.get_schema_hash() != base_hash:
                    raise AssertionError(
                        "Distiller mutated structural schema_hash "
                        f"({base_hash} -> {distilled_schema.get_schema_hash()})"
                    )
                save_schema_to_yaml(distilled_schema, self.artifacts_dir / "distilled_schema.yaml")

            report_payload = {
                "baseline_val_score": round(baseline_val_score, 6),
                "best_val_score": round(best_val_score, 6),
                "accepted_iterations": accepted_count,
                "cost_usd_total": cost_usd_total,
                "best_field_descriptions": best_descriptions,
                "tool_routing_demos_count": len(best_tool_demos),
                "extraction_demos_count": len(best_ext_demos),
                "iterations": iterations_log,
            }
            atomic_write_json(
                self.artifacts_dir / "distillation_report.json",
                report_payload,
                indent=2,
                ensure_ascii=False,
            )

        result = DistillationResult(
            best_instruction=best_instruction,
            best_field_descriptions=best_descriptions,
            best_tool_routing_demos=best_tool_demos,
            best_extraction_demos=best_ext_demos,
            best_val_score=best_val_score,
            baseline_val_score=baseline_val_score,
            iterations=iterations_log,
            accepted_iterations=accepted_count,
            cost_usd_total=cost_usd_total,
        )
        return best_agent, result
