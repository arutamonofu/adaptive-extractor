"""Stage 04: Parse Visuals (04_parse_visuals).

Parallel visual parsing with type-specific prompts and RDKit validation.
Extracts structured tables, charts, and chemical molecular structures.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import inspect
import logging
import time
from pathlib import Path
from typing import Any, Optional, Union

from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.profile_utils import (
    build_stage_fingerprint,
    resolve_ingestion_profile,
)
from ae.ingestion.parsers.gemini.schemas import (
    ChartParseResult,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    TableParseResult,
)
from ae.ingestion.parsers.gemini.stages.context import extract_local_text_context
from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
    _has_truncated_smiles,
    detect_visual_parse_silent_error,
)

logger = logging.getLogger(__name__)

VisualParseResult = Union[
    MolecularParseResult,
    ChartParseResult,
    TableParseResult,
]


def _read_prompt(name: str) -> str:
    path = Path(__file__).resolve().parent.parent / "prompts" / "04_parse_visuals" / name
    return path.read_text(encoding="utf-8")


def _usable_molecular_entity_count(result: Any) -> int:
    entities = getattr(result, "entities", None) or []
    count = 0
    for ent in entities:
        smiles = str(getattr(ent, "smiles", "") or "").strip()
        if smiles and not _has_truncated_smiles(smiles):
            count += 1
    return count


_COORDINATION_PROMPT_FRAGMENT = "molecular_structure_coordination.txt"
_COORDINATION_PROMPT_HEADER = "### Coordination Complex Rules (OCSR):"
_COORDINATION_PROMPT_BLOCK = _read_prompt(_COORDINATION_PROMPT_FRAGMENT)


def _append_coordination_block(template: str) -> str:
    """Append the coordination-complex prompt fragment exactly once."""
    block = _COORDINATION_PROMPT_BLOCK.strip()
    if not block or _COORDINATION_PROMPT_HEADER in template:
        return template
    return f"{template.rstrip()}\n\n{block}\n"


def _prepare_parse_prompt_components(
    visual: ManifestVisual,
    caption: str,
    crops_count: int,
    context: str = "",
    *,
    visual_domain_profile: Any = None,
    config: Any = None,
) -> tuple[str, str, str, str, str, type[VisualParseResult]]:
    """Load template and dynamic metadata/suffixes for a visual parse request."""
    desc = visual.description
    panel = (
        f"Panel {getattr(visual, 'panel_label', '')}"
        if getattr(visual, "panel_label", None)
        else ""
    )
    full_desc = f"{panel}: {desc}".strip(": ")
    ctx_text = context.strip() if context and context.strip() else "(none)"

    profile = resolve_ingestion_profile(config, visual_domain_profile)
    enable_markush = True if profile is None else bool(profile.enable_markush)

    suffix_notes = ""
    panel_lbl = getattr(visual, "panel_label", None)
    if visual.type == "table":
        template = _read_prompt("table.txt")
        if crops_count > 1:
            suffix_notes += (
                "\n\nNote: The attached images are sequential page fragments of the SAME "
                "multi-page table. Stitch all rows together into one unified table output. "
                "Do not duplicate column headers."
            )
        schema_class: type[VisualParseResult] = TableParseResult
    elif visual.type == "chart":
        template = _read_prompt("chart.txt")
        schema_class = ChartParseResult
    elif visual.type == "microscopy":
        template = _read_prompt("chart.txt")
        suffix_notes += (
            "\n\nNote: This is a microscopy/characterization image. Extract any printed "
            "scale bars, particle/feature dimensions, morphology descriptors, and embedded "
            "quantitative overlays/annotations into chart_type, data_table, and annotations."
        )
        schema_class = ChartParseResult
    elif visual.type == "mixed":
        if profile is not None and str(profile.default_visual_type).lower() == "table":
            template = _read_prompt("table.txt")
            schema_class = TableParseResult
        else:
            template = _read_prompt("chart.txt")
            schema_class = ChartParseResult
        suffix_notes += (
            "\n\nNote: Extract all visible quantitative data, labels, and annotations accurately."
        )
    elif visual.type == "molecular_structure":
        template = _read_prompt("molecular_structure.txt")
        allow_coordination = (
            bool(getattr(profile, "allow_coordination_complexes", False))
            if profile is not None
            else False
        )
        if not enable_markush:
            template = template.replace(" or expanded Markush series", "")
            template = _strip_markush_guidelines(template)
        if allow_coordination:
            template = _append_coordination_block(template)
        if panel_lbl:
            if enable_markush:
                suffix_notes += (
                    f"\n\nFocus: Extract ONLY the chemical entity/series for label '{panel_lbl}' "
                    f"as described in '{desc}'. Do not extract neighboring structures from the "
                    "wider scheme or bare substituent fragments from a shared R-group legend as "
                    "standalone entities."
                )
            else:
                suffix_notes += (
                    f"\n\nFocus: Extract ONLY the structure/entity for label '{panel_lbl}' "
                    f"as described in '{desc}'."
                )
        if crops_count > 1:
            if enable_markush:
                suffix_notes += (
                    "\n\nNote: Multiple cropped images are provided for this element "
                    "(e.g., core scaffold + separated R-group legend). Use all images together "
                    "to assemble full structures."
                )
            else:
                suffix_notes += (
                    "\n\nNote: Multiple cropped images are provided for this element. "
                    "Use all images together to extract the complete structure."
                )
        schema_class = MolecularParseResult
    elif profile is not None:
        template = _read_prompt("chart.txt")
        schema_class = ChartParseResult
    else:
        raise ValueError(f"Unknown visual type: {visual.type}")

    return template, caption, full_desc, ctx_text, suffix_notes, schema_class


def _substitute_parse_template(template: str, caption: str, full_desc: str, ctx_text: str) -> str:
    return (
        template.replace("{caption}", caption)
        .replace("{description}", full_desc)
        .replace("{context}", ctx_text)
    )


def compose_parse_prompt(
    visual: ManifestVisual,
    caption: str,
    crops_count: int,
    context: str = "",
    *,
    visual_domain_profile: Any = None,
    config: Any = None,
) -> tuple[str, type[VisualParseResult]]:
    """Compose the prompt and select the response schema based on visual type."""
    template, cap, full_desc, ctx_text, suffix_notes, schema_class = (
        _prepare_parse_prompt_components(
            visual,
            caption,
            crops_count,
            context=context,
            visual_domain_profile=visual_domain_profile,
            config=config,
        )
    )
    prompt = _substitute_parse_template(template, cap, full_desc, ctx_text) + suffix_notes
    return prompt, schema_class


def _strip_markush_guidelines(sys_prompt: str) -> str:
    """Remove Markush/R-group expansion rules when enable_markush is False."""
    coordination_block = ""
    coord_idx = sys_prompt.find(_COORDINATION_PROMPT_HEADER)
    if coord_idx != -1:
        coordination_block = sys_prompt[coord_idx:].strip()
        sys_prompt = sys_prompt[:coord_idx].rstrip()
    if "4. **Series & Markush expansion**:" in sys_prompt:
        sys_prompt = sys_prompt.split("4. **Series & Markush expansion**:", 1)[0].rstrip()
    filtered = [
        ln
        for ln in sys_prompt.splitlines()
        if "markush" not in ln.lower() and "[*:1]" not in ln and "attachment_points" not in ln
    ]
    stripped = "\n".join(filtered).strip()
    if coordination_block:
        return f"{stripped}\n\n{coordination_block}".strip()
    return stripped


def split_parse_prompt(
    visual: ManifestVisual,
    caption: str,
    crops_count: int,
    context: str = "",
    *,
    visual_domain_profile: Any = None,
    config: Any = None,
) -> tuple[str, str, type[VisualParseResult]]:
    """Split a visual parse prompt into static system_instruction and dynamic user prompt."""
    template, cap, full_desc, ctx_text, suffix_notes, schema_class = (
        _prepare_parse_prompt_components(
            visual,
            caption,
            crops_count,
            context=context,
            visual_domain_profile=visual_domain_profile,
            config=config,
        )
    )
    profile = resolve_ingestion_profile(config, visual_domain_profile)
    cap_marker = "Caption:"
    rules_marker = "\n### "
    if cap_marker in template and rules_marker in template:
        idx_cap = template.index(cap_marker)
        idx_rules = template.index(rules_marker, idx_cap)
        task_line = template[:idx_cap].strip()
        dyn_tpl = template[idx_cap:idx_rules].strip()
        rules_block = template[idx_rules:].strip()
        if (
            visual.type == "molecular_structure"
            and profile is not None
            and not profile.enable_markush
        ):
            task_line = task_line.replace(" or expanded Markush series", "")
            rules_block = _strip_markush_guidelines(rules_block)
        static_sys_prompt = f"{task_line}\n\n{rules_block}".strip()
        dynamic_user_prompt = (
            _substitute_parse_template(dyn_tpl, cap, full_desc, ctx_text) + suffix_notes
        )
        return static_sys_prompt, dynamic_user_prompt, schema_class
    return (
        "",
        _substitute_parse_template(template, cap, full_desc, ctx_text) + suffix_notes,
        schema_class,
    )


def parse_single_visual(
    client: GeminiClient,
    visual: ManifestVisual,
    crop_paths: list[Path],
    caption: str,
    config: Any,
    context: str = "",
    doc_id: Optional[str] = None,
    *,
    visual_domain_profile: Any = None,
    full_doc_text: str = "",
) -> VisualParseResult:
    """Execute Gemini parsing for a single visual."""
    profile = resolve_ingestion_profile(config, visual_domain_profile)
    static_sys_prompt, dynamic_user_prompt, schema_class = split_parse_prompt(
        visual,
        caption,
        len(crop_paths),
        context=context,
        visual_domain_profile=profile,
        config=config,
    )
    stage_sub = (
        visual.type
        if visual.type in ("table", "chart", "molecule", "molecular_structure")
        else (
            "table"
            if visual.type == "mixed"
            and profile is not None
            and str(profile.default_visual_type).lower() == "table"
            else "chart"
        )
    )
    stage_cfg = config.gemini.get_stage_config("parse_visuals", sub_stage=stage_sub)

    # Adaptive thinking_level: single-page tables use 'low', multi-page tables keep configured level
    adaptive_tbl = getattr(getattr(config, "execution", None), "adaptive_table_thinking", None)
    if adaptive_tbl is None:
        adaptive_tbl = getattr(getattr(config, "gemini", None), "adaptive_table_thinking", True)
    thinking_level = stage_cfg.thinking_level
    if (
        adaptive_tbl
        and visual.type == "table"
        and len(crop_paths) == 1
        and not getattr(visual, "panel_label", None)
        and str(thinking_level or "").lower() == "medium"
    ):
        thinking_level = "low"

    silent_guard = getattr(getattr(config, "execution", None), "silent_error_guard", None)
    if silent_guard is None:
        silent_guard = getattr(getattr(config, "gemini", None), "silent_error_guard", True)

    contents = list(crop_paths) + [dynamic_user_prompt]
    sys_kw = {"system_instruction": static_sys_prompt} if static_sys_prompt else {}
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )
    try:
        res = client.generate_structured(
            contents,
            response_schema=schema_class,
            stage_name=f"parse_{visual.type}",
            model=stage_cfg.model,
            temperature=stage_cfg.temperature,
            max_output_tokens=stage_cfg.max_output_tokens,
            media_resolution=stage_cfg.media_resolution,
            thinking_level=thinking_level,
            thinking_budget=stage_cfg.thinking_budget,
            **prov_kw,
            **sys_kw,
        )
    except Exception as exc:
        logger.error(f"Parsing failed for visual '{visual.id}': {exc}")
        if schema_class is TableParseResult:
            return TableParseResult(status="failed", content="")
        if schema_class is ChartParseResult:
            return ChartParseResult(status="failed")
        return MolecularParseResult(status="failed")

    if silent_guard:
        visual_caption = caption or getattr(visual, "caption", None)
        visual_description = getattr(visual, "description", None)
        visual_panel_label = getattr(visual, "panel_label", None)
        err_reason = detect_visual_parse_silent_error(
            res,
            visual.type,
            caption=visual_caption,
            description=visual_description,
            panel_label=visual_panel_label,
        )
        if err_reason:
            base_temp = getattr(stage_cfg, "temperature", None)
            retry_temp = max(float(base_temp), 0.5) if isinstance(base_temp, (int, float)) else 0.5
            logger.warning(
                f"Silent-Error Guard triggered on visual '{visual.id}' ({err_reason}); "
                f"retrying at temperature={retry_temp}..."
            )
            if hasattr(client, "record_event"):
                if doc_id is not None:
                    client.record_event("silent_error_retries", doc_id=doc_id)
                else:
                    client.record_event("silent_error_retries")
            try:
                retry_res = client.generate_structured(
                    contents,
                    response_schema=schema_class,
                    stage_name=f"parse_{visual.type}",
                    model=stage_cfg.model,
                    temperature=retry_temp,
                    max_output_tokens=stage_cfg.max_output_tokens,
                    media_resolution=stage_cfg.media_resolution,
                    thinking_level=thinking_level,
                    thinking_budget=stage_cfg.thinking_budget,
                    **prov_kw,
                    **sys_kw,
                )
                retry_reason = detect_visual_parse_silent_error(
                    retry_res,
                    visual.type,
                    caption=visual_caption,
                    description=visual_description,
                    panel_label=visual_panel_label,
                )
                retry_status = getattr(retry_res, "status", "success")
                if retry_status != "success":
                    keep_retry = False
                elif isinstance(res, MolecularParseResult) and isinstance(
                    retry_res, MolecularParseResult
                ):
                    res_usable = _usable_molecular_entity_count(res)
                    retry_usable = _usable_molecular_entity_count(retry_res)
                    if retry_reason is None:
                        keep_retry = retry_usable >= res_usable
                    else:
                        keep_retry = retry_usable > res_usable
                else:
                    keep_retry = retry_reason is None
                if keep_retry:
                    res = retry_res
            except Exception as retry_exc:
                logger.warning(f"Silent-Error Guard retry failed for '{visual.id}': {retry_exc}")

    # Step 4: RDKit validation & semantic OCSR oracle self-correction for chemical structures
    mol_cfg = getattr(config.gemini, "molecules", None) if hasattr(config, "gemini") else None
    cfg_validate_rdkit = getattr(mol_cfg, "validate_rdkit", True) if mol_cfg is not None else True
    should_run_rdkit = (
        bool(profile.enable_rdkit) and bool(cfg_validate_rdkit)
        if profile is not None
        else bool(cfg_validate_rdkit)
    )
    if isinstance(res, MolecularParseResult) and res.entities and should_run_rdkit:
        from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
            validate_and_correct_entities,
        )

        logger.info(
            f"Validating {len(res.entities)} chemical entities via RDKit for '{visual.id}'…"
        )
        max_attempts = getattr(mol_cfg, "max_retries", 1) if mol_cfg is not None else 1
        val_kwargs: dict[str, Any] = {}
        if profile is not None:
            val_kwargs["visual_domain_profile"] = profile
        if full_doc_text:
            val_kwargs["full_doc_text"] = full_doc_text
        try:
            corrected_entities, _ = validate_and_correct_entities(
                entities=res.entities,
                crop_paths=crop_paths,
                client=client,
                config=config,
                stage_model=stage_cfg.model,
                max_attempts=max_attempts,
                stage_name="rdkit_correction",
                context=context,
                **val_kwargs,
            )
            res.entities = corrected_entities
        except Exception as val_exc:
            logger.warning(
                f"RDKit/oracle validation failed unexpectedly for '{visual.id}': {val_exc}; "
                "preserving raw extracted entities."
            )
            for ent in res.entities:
                if getattr(ent, "smiles", None) and getattr(ent, "rdkit_error", None) is None:
                    ent.rdkit_error = f"Validation error: {val_exc}"

    return res


def run_parse_visuals(
    client: GeminiClient,
    manifest: Manifest,
    crops: dict[str, list[Path]],
    artifacts: ArtifactManager,
    config: Any,
    *,
    visual_domain_profile: Any = None,
) -> dict[str, VisualParseResult]:
    """Execute Stage 04: parse data from cropped visuals in parallel."""
    profile = resolve_ingestion_profile(config, visual_domain_profile)
    stage_fp = build_stage_fingerprint(
        "parse_visuals",
        config,
        visual_domain_profile=profile,
        parse_visuals_subdir=getattr(artifacts, "_parse_visuals_subdir", None),
    )
    if not artifacts.has_valid_stage_meta("parse_visuals", stage_fp):
        artifacts.invalidate_from_stage("parse_visuals")

    results: dict[str, VisualParseResult] = {}
    pending_visuals: list[ManifestVisual] = []

    # Check cached parse results
    for vis in manifest.visuals:
        cached_file = artifacts.parsed_visuals_dir / f"{vis.id}.json"
        if cached_file.exists():
            try:
                raw_data = artifacts.load_json(cached_file)
                _, schema_cls = compose_parse_prompt(
                    vis,
                    "",
                    1,
                    visual_domain_profile=profile,
                    config=config,
                )
                cached_obj = schema_cls.model_validate(raw_data)
                if getattr(cached_obj, "status", "success") != "failed":
                    results[vis.id] = cached_obj
                    continue
            except Exception as e:
                logger.warning(f"Could not load cached parsed result for '{vis.id}': {e}")
        pending_visuals.append(vis)

    if not pending_visuals:
        logger.info("Stage 04 [parse_visuals]: All visuals already parsed or none present.")
        return results

    # Build caption lookup from Stage 1 placeholders and optional text context
    caption_map: dict[str, str] = {}
    if artifacts.placeholders_json_path.exists():
        raw_ph = artifacts.load_json(artifacts.placeholders_json_path)
        caption_map = {item["id"]: item.get("caption", "") for item in raw_ph}

    source_md = ""
    if artifacts.text_md_path.exists():
        source_md = artifacts.load_text(artifacts.text_md_path)

    def _supports_full_doc_text(fn: Any) -> bool:
        try:
            sig = inspect.signature(fn)
            return "full_doc_text" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    can_pass_full_doc = bool(source_md) and _supports_full_doc_text(parse_single_visual)
    max_workers = getattr(config.gemini, "max_concurrent_requests", 4)
    logger.info(
        f"Stage 04 [parse_visuals]: Parsing {len(pending_visuals)} visual(s) in parallel (workers="
        f"{max_workers})…",
    )

    def _fail_stub(v: ManifestVisual) -> VisualParseResult:
        if v.type == "table" or (
            v.type == "mixed"
            and profile is not None
            and str(profile.default_visual_type).lower() == "table"
        ):
            return TableParseResult(status="failed", content="")
        if v.type in ("chart", "microscopy", "mixed") or (
            v.type != "molecular_structure" and profile is not None
        ):
            return ChartParseResult(status="failed")
        return MolecularParseResult(status="failed")

    def _ctx_for(vis_item: ManifestVisual) -> str:
        if not source_md:
            return ""
        ctx_kwargs: dict[str, Any] = {
            "caption_map": caption_map,
            "description": vis_item.description,
        }
        if profile is not None:
            ctx_kwargs["enable_chemistry_callouts"] = profile.enable_chemistry_callouts
        return extract_local_text_context(source_md, vis_item.id, **ctx_kwargs)

    failed_visuals: dict[str, Exception] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_id = {}
        for vis in pending_visuals:
            crop_list = crops.get(vis.id, [])
            if not crop_list:
                logger.warning(f"No crop images found for visual '{vis.id}'. Marking as failed.")
                results[vis.id] = _fail_stub(vis)
                continue

            cap = caption_map.get(vis.id, "")
            vis_ctx = _ctx_for(vis)
            ctx = contextvars.copy_context()
            pv_kwargs: dict[str, Any] = {}
            if profile is not None:
                pv_kwargs["visual_domain_profile"] = profile
            if can_pass_full_doc:
                pv_kwargs["full_doc_text"] = source_md
            def _run_parse(
                v: ManifestVisual = vis,
                cl: list[Path] = crop_list,
                c: str = cap,
                vc: str = vis_ctx,
                kw: dict[str, Any] = pv_kwargs,
            ) -> VisualParseResult:
                return parse_single_visual(client, v, cl, c, config, vc, **kw)

            future = executor.submit(ctx.run, _run_parse)
            future_to_id[future] = vis.id

        for future in concurrent.futures.as_completed(future_to_id):
            v_id = future_to_id[future]
            try:
                res = future.result()
                if getattr(res, "status", "success") == "failed":
                    logger.warning(
                        f"Parsing returned status='failed' for visual '{v_id}'; queueing retry."
                    )
                    failed_visuals[v_id] = RuntimeError(f"Visual '{v_id}' returned status='failed'")
                else:
                    results[v_id] = res
                    artifacts.save_json(artifacts.parsed_visuals_dir / f"{v_id}.json", res)
            except Exception as exc:
                logger.error(f"Parsing failed for visual '{v_id}': {exc}")
                failed_visuals[v_id] = exc

    # Retry failed visuals sequentially once
    if failed_visuals:
        logger.warning(f"Retrying parsing on {len(failed_visuals)} failed visual(s) sequentially…")
        vis_map = {v.id: v for v in pending_visuals}
        for v_id in list(failed_visuals.keys()):
            retry_vis = vis_map.get(v_id)
            if not retry_vis:
                continue
            crop_list = crops.get(v_id, [])
            if not crop_list:
                continue
            cap = caption_map.get(v_id, "")
            vis_ctx = _ctx_for(retry_vis)
            time.sleep(2.0)
            try:
                pv_kwargs = {"visual_domain_profile": profile} if profile is not None else {}
                if can_pass_full_doc:
                    pv_kwargs["full_doc_text"] = source_md
                res = parse_single_visual(
                    client,
                    retry_vis,
                    crop_list,
                    cap,
                    config,
                    context=vis_ctx,
                    **pv_kwargs,
                )
                if getattr(res, "status", "success") == "failed":
                    raise RuntimeError(f"Retry returned status='failed' for visual '{v_id}'")
                results[v_id] = res
                artifacts.save_json(artifacts.parsed_visuals_dir / f"{v_id}.json", res)
                del failed_visuals[v_id]
            except Exception as retry_exc:
                logger.error(f"Retry failed for visual '{v_id}': {retry_exc}")
                fail_stub = _fail_stub(retry_vis)
                results[v_id] = fail_stub
                cached_path = artifacts.parsed_visuals_dir / f"{v_id}.json"
                preserve_existing = False
                if cached_path.exists():
                    try:
                        prev_raw = artifacts.load_json(cached_path)
                        if isinstance(prev_raw, dict) and prev_raw.get("status") not in (
                            None,
                            "failed",
                        ):
                            preserve_existing = True
                    except Exception:
                        pass
                if not preserve_existing:
                    artifacts.save_json(cached_path, fail_stub)

    if not failed_visuals and all(
        getattr(r, "status", "success") != "failed" for r in results.values()
    ):
        artifacts.write_stage_meta("parse_visuals", stage_fp)
    max_workers = getattr(config.gemini, "max_concurrent_requests", 4)
    logger.info(f"Stage 04 [parse_visuals]: Completed parsing for {len(results)} visual(s).")
    return results


# Alias for backward compatibility
run_parse = run_parse_visuals
