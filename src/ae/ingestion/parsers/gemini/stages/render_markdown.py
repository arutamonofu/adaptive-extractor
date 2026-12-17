"""Render Manifest (Stage 4) and Markdown assembling utilities."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from ae.core.storage.artifact_status import (
    ArtifactStatusEntry,
    ArtifactStatusRegistry,
    merge_artifact_status_entries,
    normalize_artifact_statuses,
    save_artifact_status_registry,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.schemas import (
    ChartParseResult,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PipelineSummary,
    TableParseResult,
    VisualDecomposition,
    VisualParseRecord,
)

logger = logging.getLogger(__name__)

_VISUAL_BLOCK_RE = re.compile(
    r"<visual\s+id=[\"'](?P<id>(?!\.\.?[\"'])[A-Za-z0-9_.-]+)[\"'](?:\s*/>|\s*>(?P<caption>.*?)</visual>)",
    re.DOTALL,
)

_SINGLE_VISUAL_BLOCK_RE = re.compile(
    r"<visual\s+id=[\"'](?P<id>[^\"']+)[\"'][^>]*>(?P<body>.*?)</visual>",
    re.DOTALL,
)

_UNPARSED_ELEMENT_RE = re.compile(
    r"<(?:element|atom)\s+id=[\"'](?P<id>[^\"']+)[\"'][^>]*>\[Unparsed[^<]*\]</(?:element|atom)>",
    re.IGNORECASE,
)
_UNPARSED_ATOM_RE = _UNPARSED_ELEMENT_RE
_PIPE_SEP_LINE_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$",
    re.MULTILINE,
)
_ORACLE_NOTES_COMMENT_RE = re.compile(r"<!--\s*oracle_notes:\s*(.*?)\s*-->", re.DOTALL)
_MISMATCH_ENTRY_RE = re.compile(r"(?:^|;\s*)[^;]*?:\s*mismatch_flagged\b")


def strip_oracle_notes_comments(text: str) -> str:
    """Remove only ``<!-- oracle_notes: ... -->`` comments from text."""
    return _ORACLE_NOTES_COMMENT_RE.sub("", text or "")


def count_mismatch_flagged_from_markdown(rendered_markdown: str) -> int:
    """Count mismatch_flagged entries inside <!-- oracle_notes: ... --> comments."""
    if not rendered_markdown:
        return 0
    total = 0
    for match in _ORACLE_NOTES_COMMENT_RE.finditer(rendered_markdown):
        total += len(_MISMATCH_ENTRY_RE.findall(match.group(1)))
    return total


_ORACLE_NOTE_ENTRY_SPLIT_RE = re.compile(
    r";\s*(?=[^;]*?:\s*(?:mismatch_flagged|oracle_note|invalid_value|"
    r"verification_mismatch|verification_warning|override_note)\b)"
)


def _split_oracle_note_entries(payload: str) -> list[str]:
    """Split oracle_notes entries even when details contain parentheses/semicolons."""
    return [
        piece.strip()
        for piece in _ORACLE_NOTE_ENTRY_SPLIT_RE.split(payload or "")
        if piece.strip()
    ]


def _parse_oracle_note_entry(
    raw_entry: str, *, visual_id: Optional[str] = None
) -> Optional[ArtifactStatusEntry]:
    match = re.match(
        r"^(?P<label>.+?):\s*(?P<tag>[a-z][a-z0-9_]*)\b"
        r"(?:\s*\((?P<detail>.*)\))?\s*$",
        raw_entry.strip(),
        re.DOTALL,
    )
    if not match:
        return None
    label = match.group("label").strip()
    tag = match.group("tag").strip()
    detail = (match.group("detail") or "").strip() or None
    if not label:
        return None
    if tag == "mismatch_flagged":
        return ArtifactStatusEntry(
            visual_id=visual_id,
            entity_id=label,
            valid=True,
            mismatch=True,
            code="verification_mismatch",
            detail=detail,
        )
    if tag == "oracle_note":
        return ArtifactStatusEntry(
            visual_id=visual_id,
            entity_id=label,
            valid=True,
            mismatch=False,
            code="override_note",
            detail=detail,
        )
    if tag == "invalid_value":
        return ArtifactStatusEntry(
            visual_id=visual_id,
            entity_id=label,
            valid=False,
            mismatch=False,
            code="invalid_value",
            detail=detail,
        )
    return ArtifactStatusEntry(
        visual_id=visual_id,
        entity_id=label,
        valid=True,
        mismatch=("mismatch" in tag.lower()),
        code=tag,
        detail=detail,
    )


def collect_entity_artifact_statuses(
    entities: list[Any],
    *,
    visual_id: Optional[str] = None,
    element_id: Optional[str] = None,
) -> list[ArtifactStatusEntry]:
    """Map entity validation/OCSR diagnostics to the domain-independent status contract.

    Only problematic entities produce entries; valid entities keep prompts compact.
    """
    entries: list[ArtifactStatusEntry] = []
    for ent in entities or []:
        label = str(getattr(ent, "label", "") or "").strip()
        if not label:
            continue
        status = getattr(ent, "provenance_status", None)
        notes = (getattr(ent, "oracle_notes", None) or "").strip()
        notes_lower = notes.lower()
        is_override = "overrid" in notes_lower
        has_vicor_note = "visual_roundtrip_" in notes_lower
        smiles_valid = getattr(ent, "smiles_valid", True) is not False
        is_mismatch = status == "mismatch_flagged"
        if smiles_valid and not is_mismatch and not is_override and not has_vicor_note:
            continue
        if not smiles_valid:
            code = "invalid_value"
        elif is_mismatch:
            code = "verification_mismatch"
        else:
            code = "override_note"
        detail = notes or (getattr(ent, "rdkit_error", None) or "").strip() or None
        entries.append(
            ArtifactStatusEntry(
                visual_id=visual_id,
                element_id=element_id,
                entity_id=label,
                valid=smiles_valid,
                mismatch=is_mismatch,
                code=code,
                detail=detail,
            )
        )
    return normalize_artifact_statuses(entries)


def extract_artifact_statuses_from_markdown(
    markdown: str,
    *,
    visual_id: Optional[str] = None,
) -> list[ArtifactStatusEntry]:
    """Best-effort structured extraction from legacy ``<!-- oracle_notes: ... -->`` comments."""
    if not markdown:
        return []
    visual_spans: list[tuple[int, int, str]] = []
    if visual_id is None:
        for block in _SINGLE_VISUAL_BLOCK_RE.finditer(markdown):
            visual_spans.append(
                (block.start(), block.end(), (block.group("id") or "").strip())
            )
    entries: list[ArtifactStatusEntry] = []
    for comment in _ORACLE_NOTES_COMMENT_RE.finditer(markdown):
        resolved_visual_id = visual_id
        if resolved_visual_id is None:
            pos = comment.start()
            for start, end, span_visual_id in visual_spans:
                if start <= pos < end:
                    resolved_visual_id = span_visual_id
                    break
        for raw_entry in _split_oracle_note_entries(comment.group(1)):
            parsed = _parse_oracle_note_entry(raw_entry, visual_id=resolved_visual_id)
            if parsed is not None:
                entries.append(parsed)
    return normalize_artifact_statuses(entries)


def collect_visual_artifact_statuses(
    parse_result: Any,
    *,
    visual_id: Optional[str] = None,
    rendered_markdown: Optional[str] = None,
) -> list[ArtifactStatusEntry]:
    """Collect statuses from a parse result object and/or its rendered markdown."""
    entries: list[ArtifactStatusEntry] = []
    if hasattr(parse_result, "entities") and getattr(parse_result, "entities", None):
        entries.extend(
            collect_entity_artifact_statuses(
                list(parse_result.entities),
                visual_id=visual_id,
            )
        )
    if isinstance(parse_result, VisualParseRecord):
        entries.extend(
            extract_artifact_statuses_from_markdown(
                parse_result.rendered_markdown,
                visual_id=visual_id,
            )
        )
        for inv in parse_result.invalid_smiles or []:
            if not isinstance(inv, dict):
                continue
            label = str(inv.get("label") or "").strip()
            if not label:
                continue
            entries.append(
                ArtifactStatusEntry(
                    visual_id=visual_id,
                    element_id=(str(inv.get("element_id")) if inv.get("element_id") else None),
                    entity_id=label,
                    valid=False,
                    mismatch=False,
                    code="invalid_value",
                    detail=str(inv.get("error") or "").strip() or None,
                )
            )
    elif not entries and rendered_markdown:
        entries.extend(
            extract_artifact_statuses_from_markdown(
                rendered_markdown,
                visual_id=visual_id,
            )
        )
    return normalize_artifact_statuses(entries)


def save_visual_entity_status_registry(
    artifacts: ArtifactManager,
    entries: list[Any],
    *,
    doc_id: Optional[str] = None,
) -> ArtifactStatusRegistry:
    """Persist the structured per-document status sidecar next to the markdown."""
    return save_artifact_status_registry(
        artifacts.visual_entity_status_path,
        entries,
        doc_id=doc_id or artifacts.doc_name,
    )


def merge_visual_entity_status_entries(
    groups: list[list[Any]],
) -> list[ArtifactStatusEntry]:
    """Re-export of the core merge helper for ingestion callers."""
    return merge_artifact_status_entries(*groups)


def extract_unparsed_visual_ids(doc_text: str) -> list[str]:
    """Return list of visual and element IDs that are still unparsed stubs in doc_text."""
    unparsed: list[str] = []
    for match in _SINGLE_VISUAL_BLOCK_RE.finditer(doc_text):
        vis_id = match.group("id").strip()
        body = match.group("body").strip()
        if (
            _PIPE_SEP_LINE_RE.search(body)
            or "<table" in body.lower()
            or "Chemical Entities" in body
            or "*[Parsing failed]*" in body
            or f"[{vis_id}: parsing failed]" in body
        ):
            continue
        if re.search(r"^\s*>\s+", body, re.MULTILINE):
            unparsed.append(vis_id)

    # Detect unparsed sub-elements within partially enriched visuals
    for match in _UNPARSED_ELEMENT_RE.finditer(doc_text):
        elem_id = match.group("id").strip()
        if elem_id and elem_id not in unparsed:
            unparsed.append(elem_id)

    return unparsed


def has_unparsed_visuals(doc_text: str) -> bool:
    """Check whether doc_text contains at least one unparsed visual manifest stub."""
    return bool(extract_unparsed_visual_ids(doc_text))


def render_manifest_stub(visual: ManifestVisual, caption: str) -> str:
    """Render deterministic visual manifest placeholder stub for unextracted visual."""
    lines = [f'<visual id="{visual.id}" type="{visual.type}">']
    if caption.strip():
        lines.append(caption.strip())
    if visual.description.strip():
        lines.append(f"> {visual.description.strip()}")
    lines.append("</visual>")
    return "\n".join(lines)


def replace_manifest_with_enrichment(
    doc_text: str, visual_id: str, enrichment_text: str
) -> str:
    """Replace manifest stub or existing visual block for visual_id."""
    esc_id = re.escape(visual_id)
    vis_pat = re.compile(
        rf"<visual\s+id=[\"']{esc_id}[\"'](?:\s+[^>]*)?(?<!/)>.*?</visual>|<visual\s+id=[\"']{esc_id}[\"'](?:\s+[^>]*)?/>",
        re.DOTALL,
    )
    if vis_pat.search(doc_text):
        cleaned = enrichment_text.strip()
        return vis_pat.sub(lambda _: cleaned, doc_text)

    # If nowhere found, append to the end
    return doc_text.rstrip() + f"\n\n{enrichment_text.strip()}\n"


def _format_attachment_point(ap: Any) -> str:
    """Format a single AttachmentPoint, annotating floating ring attachments."""
    variable = str(getattr(ap, "variable", "") or "").strip()
    if (
        getattr(ap, "attachment_type", "atom") == "ring_variable"
        and "variable ring position" not in variable.lower()
    ):
        variable = (
            f"{variable} (variable ring position)"
            if variable
            else "(variable ring position)"
        )
    return f"`{ap.placeholder}` = {variable}"


def _render_entities_table(entities: list[Any]) -> list[str]:
    """Render a Markdown table for chemical entities, including attachment points when present."""
    has_attachments = any(getattr(ent, "attachment_points", None) for ent in entities)
    if has_attachments:
        lines = [
            "| Label | SMILES | Attachment Points |",
            "| :--- | :--- | :--- |",
        ]
        for ent in entities:
            aps = getattr(ent, "attachment_points", None) or []
            ap_str = "; ".join(_format_attachment_point(ap) for ap in aps) if aps else "-"
            lines.append(f"| **{ent.label}** | `{ent.smiles}` | {ap_str} |")
    else:
        lines = [
            "| Label | SMILES |",
            "| :--- | :--- |",
        ]
        for ent in entities:
            lines.append(f"| **{ent.label}** | `{ent.smiles}` |")

    notes: list[str] = []
    for ent in entities:
        status = getattr(ent, "provenance_status", None)
        oracle_notes = (getattr(ent, "oracle_notes", None) or "").strip()
        notes_lower = oracle_notes.lower()
        is_override = "overrid" in notes_lower
        has_vicor_note = "visual_roundtrip_" in notes_lower
        is_invalid = getattr(ent, "smiles_valid", True) is False
        if status == "mismatch_flagged" or is_override or has_vicor_note or is_invalid:
            if is_invalid and status != "mismatch_flagged":
                tag = "invalid_value"
            else:
                tag = status or "oracle_note"
            detail = (oracle_notes or (getattr(ent, "rdkit_error", None) or "")).replace("--", "-")
            entry = f"{ent.label}: {tag}" + (f" ({detail})" if detail else "")
            notes.append(entry)
    if notes:
        lines.append(f"<!-- oracle_notes: {'; '.join(notes)} -->")
    return lines


def _render_molecules_body(result: MolecularParseResult) -> list[str]:
    lines = []
    if getattr(result, "status", "success") != "success":
        lines.append("*[Parsing failed]*")
        return lines

    if result.entities:
        lines.append("#### Chemical Entities")
        lines.extend(_render_entities_table(result.entities))
        lines.append("")

    return lines


def _render_chart_body(result: ChartParseResult) -> list[str]:
    lines = []
    if getattr(result, "status", "success") != "success":
        lines.append("*[Parsing failed]*")
        return lines

    if result.content:
        lines.append(result.content.strip())
        lines.append("")

    return lines


def _render_table_body(result: TableParseResult) -> list[str]:
    lines = []
    if getattr(result, "status", "success") != "success":
        lines.append("*[Parsing failed]*")
        return lines

    if result.content:
        lines.append(result.content.strip())
        lines.append("")

    return lines


def render_parse_body(parse_result: Any) -> str:
    """Render the inner markdown body for any visual parse result object."""
    if isinstance(parse_result, MolecularParseResult):
        lines = _render_molecules_body(parse_result)
    elif isinstance(parse_result, ChartParseResult):
        lines = _render_chart_body(parse_result)
    elif isinstance(parse_result, TableParseResult):
        lines = _render_table_body(parse_result)
    elif isinstance(parse_result, VisualParseRecord):
        lines = [parse_result.rendered_markdown]
    else:
        lines = ["*[Parsing failed]*"]
    return "\n".join(lines).strip()


def render_composite_block(
    decomp: VisualDecomposition,
    element_results: Optional[dict[str, Any]] = None,
    visual_id: str = "",
    **kwargs: Any,
) -> str:
    (
        "Assemble composite visual enrichment using composition_template and unified entity "
        "registry."
    )
    if element_results is None:
        element_results = kwargs.get("atom_results", {})
    template = decomp.composition_template or ""
    elements = getattr(decomp, "elements", None) or getattr(decomp, "atoms", [])
    element_map = {getattr(e, "element_id", getattr(e, "atom_id", "")): e for e in elements}
    all_entities = []
    seen_entity_keys: set[tuple[str, str]] = set()

    def _add_entities(entities: list[Any]) -> None:
        for ent in entities:
            key = (ent.label, ent.smiles)
            if key not in seen_entity_keys:
                seen_entity_keys.add(key)
                all_entities.append(ent)

    def _replace_element(match: re.Match) -> str:
        elem_id = match.group(1)
        elem_meta = element_map.get(elem_id)
        res = element_results.get(elem_id)
        label = elem_meta.label if elem_meta and elem_meta.label else elem_id

        if res is None:
            qualified_id = f"{visual_id}/{elem_id}" if visual_id else elem_id
            desc = elem_meta.description if elem_meta and elem_meta.description else ""
            e_type = elem_meta.type if elem_meta and elem_meta.type else "molecular_structure"
            desc_part = f": {desc}" if desc else ""
            return (
                f"<element id=\"{qualified_id}\" label=\"{label}\" type=\"{e_type}\">[Unparsed"
                f"{desc_part}]</element>"
            )

        if isinstance(res, MolecularParseResult):
            if res.entities:
                _add_entities(res.entities)
            return f"**{label}**"
        if isinstance(res, (ChartParseResult, TableParseResult)):
            body = render_parse_body(res)
            if body and body != "*[Parsing failed]*":
                header = f"**{label}**\n\n" if elem_meta and elem_meta.label else ""
                return f"\n\n{header}{body}\n\n"
        return f"**{label}**"

    rendered_narrative = re.sub(
        r"<(?:element|atom)\s+id=[\"']([^\"']+)[\"']\s*/>", _replace_element, template
    ).strip()

    # Collect any entities from element_results not in template
    for _e_id, res in element_results.items():
        if isinstance(res, MolecularParseResult) and res.entities:
            _add_entities(res.entities)

    if not all_entities:
        return rendered_narrative

    # Build Chemical Entities Registry table
    lines = [rendered_narrative, "", "**Chemical Entities Registry:**"]
    lines.extend(_render_entities_table(all_entities))

    return "\n".join(lines).strip()


def render_placeholder_block(
    placeholder_id: str,
    caption: str,
    visuals: list[ManifestVisual],
    parsed_visuals: dict[str, Any],
) -> str:
    """Format a single visual placeholder with its caption and parsed objects."""
    if not visuals:
        return caption.strip()

    v_type = visuals[0].type if visuals else "table"
    lines = [
        f'<visual id="{placeholder_id}" type="{v_type}">',
    ]
    if caption.strip():
        lines.append(caption.strip())
        lines.append("")

    for vis in visuals:
        parsed_res = parsed_visuals.get(vis.id)
        if parsed_res is None:
            continue

        if isinstance(parsed_res, MolecularParseResult):
            lines.extend(_render_molecules_body(parsed_res))
        elif isinstance(parsed_res, ChartParseResult):
            lines.extend(_render_chart_body(parsed_res))
        elif isinstance(parsed_res, TableParseResult):
            lines.extend(_render_table_body(parsed_res))
        elif isinstance(parsed_res, VisualParseRecord):
            lines.append(parsed_res.rendered_markdown)
        else:
            lines.append("*[Parsing failed]*")
            lines.append("")

    lines.append("</visual>")
    return "\n".join(lines)


def assemble_enriched_markdown(
    raw_md: str,
    manifest: Manifest,
    parsed_visuals: dict[str, Any],
    caption_map: dict[str, str],
) -> str:
    """Format and substitute all visual placeholders in Markdown with parsed content."""
    vis_by_id: dict[str, ManifestVisual] = {v.id: v for v in manifest.visuals}
    merged_ids: set[str] = {
        m
        for v in manifest.visuals
        for m in (getattr(v, "merged_from", None) or [])
        if m not in vis_by_id
    }

    def _replace_visual(match: re.Match) -> str:
        ph_id = match.group("id")
        if ph_id in merged_ids:
            return ""
        caption = caption_map.get(ph_id)
        if caption is None:
            raw_c = match.group("caption")
            caption = raw_c.strip() if raw_c else ""
        vis = vis_by_id.get(ph_id)
        visuals_list = [vis] if vis else []
        return render_placeholder_block(ph_id, caption, visuals_list, parsed_visuals)

    out = _VISUAL_BLOCK_RE.sub(_replace_visual, raw_md)
    if merged_ids:
        out = re.sub(r"\n{3,}", "\n\n", out)
    return out


def assemble_manifest_markdown(
    raw_md: str,
    manifest: Manifest,
    caption_map: dict[str, str],
    artifacts: ArtifactManager,
    include_cached_parses: bool = False,
) -> str:
    """Build markdown with document_id header and visual manifest stubs."""
    doc_id = artifacts.doc_name
    visuals_by_id = {v.id: v for v in manifest.visuals}
    discarded = set(manifest.discarded_ids)
    merged_ids: set[str] = {
        m
        for v in manifest.visuals
        for m in (getattr(v, "merged_from", None) or [])
        if m not in visuals_by_id
    }

    def _replace_visual(match: re.Match) -> str:
        ph_id = match.group("id")
        if ph_id in merged_ids:
            return ""
        caption = caption_map.get(ph_id)
        if caption is None:
            raw_c = match.group("caption")
            caption = raw_c.strip() if raw_c else ""

        if ph_id in discarded:
            return caption.strip()

        if include_cached_parses and ph_id in visuals_by_id:
            parsed_file = artifacts.parsed_visuals_dir / f"{ph_id}.json"
            if parsed_file.exists():
                try:
                    raw_data = artifacts.load_json(parsed_file)
                    status = raw_data.get("status")
                    rendered = raw_data.get("rendered_markdown", "")
                    if status in ("success", "partial") and rendered:
                        v_type = visuals_by_id[ph_id].type
                        inner = (
                            f"{caption.strip()}\n\n{rendered}" if caption.strip() else rendered
                        )
                        return (
                            f'<visual id="{ph_id}" type="{v_type}">\n'
                            f"{inner}\n"
                            f"</visual>"
                        )
                except Exception:
                    pass

        if ph_id in visuals_by_id:
            return render_manifest_stub(visuals_by_id[ph_id], caption)

        # If not in visuals or discarded, keep caption
        return caption.strip()

    body = _VISUAL_BLOCK_RE.sub(_replace_visual, raw_md)
    if merged_ids:
        body = re.sub(r"\n{3,}", "\n\n", body)
    doc_header = f"<!-- document_id: {doc_id} -->\n\n"
    if not body.startswith(f"<!-- document_id: {doc_id} -->"):
        return doc_header + body
    return body


def run_render_manifest(
    raw_md: str,
    manifest: Manifest,
    artifacts: ArtifactManager,
    client: Any = None,
) -> str:
    """Execute Stage 4 of lightweight Ingestion: render manifest stubs into doc.md."""
    caption_map: dict[str, str] = {}
    if artifacts.placeholders_json_path.exists():
        raw_ph = artifacts.load_json(artifacts.placeholders_json_path)
        caption_map = {item["id"]: item.get("caption", "") for item in raw_ph}

    manifest_md = assemble_manifest_markdown(
        raw_md, manifest, caption_map, artifacts, include_cached_parses=False
    )

    # Save snapshot to manifest stage and write to document_md_path
    artifacts.save_text(artifacts.manifest_enriched_text_path, manifest_md)
    artifacts.save_text(artifacts.document_md_path, manifest_md)

    # Summary
    summary = PipelineSummary()
    summary.total_placeholders = len(caption_map)
    summary.total_manifest_visuals = len(manifest.visuals)
    summary.discarded_placeholder_ids = list(manifest.discarded_ids)

    for v in manifest.visuals:
        summary.counts_by_type[v.type] = summary.counts_by_type.get(v.type, 0) + 1

    if client is not None and hasattr(client, "get_all_stage_usage"):
        usage_map = client.get_all_stage_usage()
        if isinstance(usage_map, dict):
            summary.stages_usage = usage_map
            summary.cost_usd_total = round(
                sum(float(getattr(u, "cost_usd", 0.0) or 0.0) for u in usage_map.values()),
                8,
            )
    if client is not None and hasattr(client, "get_scope_counters"):
        counters = client.get_scope_counters()
        if isinstance(counters, dict):
            summary.t4_skipped_calls = int(counters.get("t4_skipped_calls", 0) or 0)
            summary.t4_fallback_calls = int(counters.get("t4_fallback_calls", 0) or 0)
            summary.silent_error_retries = int(counters.get("silent_error_retries", 0) or 0)

    artifacts.save_json(artifacts.summary_json_path, summary)
    logger.info(
        f"Stage 4 [render_manifest]: Saved {len(manifest.visuals)} stubs to "
        f"{artifacts.document_md_path}"
    )
    return manifest_md


def run_render(
    raw_md: str,
    manifest: Manifest,
    parsed_visuals: dict[str, Any],
    artifacts: ArtifactManager,
    client: Any = None,
) -> tuple[str, PipelineSummary]:
    """Execute rendering (compatible with full visual parses or lightweight manifests)."""
    if not parsed_visuals and manifest.visuals:
        md = run_render_manifest(raw_md, manifest, artifacts, client)
        sum_data = artifacts.load_json(artifacts.summary_json_path)
        return md, PipelineSummary.model_validate(sum_data)

    caption_map: dict[str, str] = {}
    if artifacts.placeholders_json_path.exists():
        raw_ph = artifacts.load_json(artifacts.placeholders_json_path)
        caption_map = {item["id"]: item.get("caption", "") for item in raw_ph}

    vis_by_id: dict[str, ManifestVisual] = {v.id: v for v in manifest.visuals}
    merged_ids: set[str] = {
        m
        for v in manifest.visuals
        for m in (getattr(v, "merged_from", None) or [])
        if m not in vis_by_id
    }

    def _replace_visual(match: re.Match) -> str:
        ph_id = match.group("id")
        if ph_id in merged_ids:
            return ""
        caption = caption_map.get(ph_id)
        if caption is None:
            raw_c = match.group("caption")
            caption = raw_c.strip() if raw_c else ""
        vis = vis_by_id.get(ph_id)
        visuals_list = [vis] if vis else []
        return render_placeholder_block(ph_id, caption, visuals_list, parsed_visuals)

    enriched_md = _VISUAL_BLOCK_RE.sub(_replace_visual, raw_md)
    if merged_ids:
        enriched_md = re.sub(r"\n{3,}", "\n\n", enriched_md)
    doc_header = f"<!-- document_id: {artifacts.doc_name} -->\n\n"
    if not enriched_md.startswith(f"<!-- document_id: {artifacts.doc_name} -->"):
        enriched_md = doc_header + enriched_md

    artifacts.save_text(artifacts.document_md_path, enriched_md)

    status_entries: list[ArtifactStatusEntry] = []
    for vis_id, parsed_res in parsed_visuals.items():
        status_entries.extend(
            collect_visual_artifact_statuses(parsed_res, visual_id=vis_id)
        )
    save_visual_entity_status_registry(
        artifacts,
        status_entries,
        doc_id=artifacts.doc_name,
    )

    summary = PipelineSummary()
    summary.total_placeholders = len(caption_map)
    summary.total_manifest_visuals = len(manifest.visuals)
    total_mismatch_flagged = 0
    for parsed_res in parsed_visuals.values():
        if hasattr(parsed_res, "entities") and parsed_res.entities:
            total_mismatch_flagged += sum(
                1
                for ent in parsed_res.entities
                if getattr(ent, "provenance_status", None) == "mismatch_flagged"
            )
        elif isinstance(parsed_res, VisualParseRecord):
            if parsed_res.mismatch_flagged_count is not None:
                total_mismatch_flagged += parsed_res.mismatch_flagged_count
            else:
                total_mismatch_flagged += count_mismatch_flagged_from_markdown(
                    parsed_res.rendered_markdown
                )
    summary.mismatch_flagged_smiles = total_mismatch_flagged
    if client is not None and hasattr(client, "get_all_stage_usage"):
        usage_map = client.get_all_stage_usage()
        if isinstance(usage_map, dict):
            summary.stages_usage = usage_map
            summary.cost_usd_total = round(
                sum(float(getattr(u, "cost_usd", 0.0) or 0.0) for u in usage_map.values()),
                8,
            )
    if client is not None and hasattr(client, "get_scope_counters"):
        counters = client.get_scope_counters()
        if isinstance(counters, dict):
            summary.t4_skipped_calls = int(counters.get("t4_skipped_calls", 0) or 0)
            summary.t4_fallback_calls = int(counters.get("t4_fallback_calls", 0) or 0)
            summary.silent_error_retries = int(counters.get("silent_error_retries", 0) or 0)
    artifacts.save_json(artifacts.summary_json_path, summary)

    return enriched_md, summary
