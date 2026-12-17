(
    "Unit tests for declarative ExtractionToolRegistry, schema tools YAML wiring, and lazy RDKit "
    "Markush tools."
)

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ae.core.schema import (
    FieldSpec,
    RegisteredToolProvider,
    SchemaConfig,
    extract_schema_tools,
    has_extraction_tool,
    load_schema_complete,
    load_schema_from_yaml,
    load_schema_with_models,
    save_schema_to_yaml,
)
from ae.core.schema.domain_tools.chemistry import (
    assemble_markush_batch,
    assemble_markush_single,
    build_markush_assembly_tool,
    is_markush_applicable,
)
from ae.core.schema.tools import (
    ExtractionToolRegistry,
    ExtractionToolSpec,
    normalize_tool_spec,
    serialize_tool_spec,
)


def custom_unit_tool_factory() -> RegisteredToolProvider:
    from langchain_core.tools import StructuredTool

    def _convert(value: float) -> str:
        return str(value * 1000.0)

    return RegisteredToolProvider(
        name="custom_unit_converter",
        build_tool=lambda **_: StructuredTool.from_function(
            func=_convert,
            name="custom_unit_converter",
            description="Convert mM to uM",
        ),
        is_applicable=lambda doc_text: "mM" in doc_text,
        policy_hint="Use custom_unit_converter for mM values.",
    )


class TestExtractionToolRegistryAndSchema:
    def test_tool_spec_normalization_and_serialization(self):
        s1 = normalize_tool_spec("assemble_markush_smiles")
        assert s1 == ExtractionToolSpec(name="assemble_markush_smiles")
        assert serialize_tool_spec(s1) == "assemble_markush_smiles"

        s2 = normalize_tool_spec(
            {"name": "custom_tool", "params": {"precision": 2}, "enabled": False}
        )
        assert s2.name == "custom_tool"
        assert s2.params == {"precision": 2}
        assert s2.enabled is False
        d2 = serialize_tool_spec(s2)
        assert d2 == {"name": "custom_tool", "enabled": False, "params": {"precision": 2}}

    def test_registry_supports_custom_dotted_callable_and_lazy_builtin(self):
        reg = ExtractionToolRegistry()
        assert reg.has("assemble_markush_smiles") is True
        assert has_extraction_tool("assemble_markush_smiles") is True

        spec = ExtractionToolSpec(
            name="custom_unit_converter",
            callable_path=f"{__name__}:custom_unit_tool_factory",
        )
        assert reg.validate_spec(spec) == []
        provider = reg.resolve(spec)
        assert provider.name == "custom_unit_converter"
        assert provider.is_applicable("IC50 = 2 mM") is True
        assert provider.is_applicable("IC50 = 2 ug/mL") is False
        tool = provider.build_tool()
        assert tool.invoke({"value": 1.5}) == "1500.0"

        bad_spec = ExtractionToolSpec(name="nonexistent_domain_tool")
        errs = reg.validate_spec(bad_spec)
        assert len(errs) == 1
        assert "nonexistent_domain_tool" in errs[0]

    def test_schema_yaml_round_trip_and_output_model_attachment(self, tmp_path: Path):
        yaml_path = tmp_path / "schema.yaml"
        yaml_path.write_text(
            "name: demo_task\n"
            "fields:\n"
            "  compound_id:\n"
            "    type: str\n"
            "    description: Identifier\n"
            "    required: false\n"
            "compare_fields:\n"
            "  - compound_id\n"
            "float_tolerance: 0.05\n"
            "tools:\n"
            "  - name: assemble_markush_smiles\n",
            encoding="utf-8",
        )

        cfg = load_schema_from_yaml(yaml_path)
        assert [t.name for t in cfg.tools] == ["assemble_markush_smiles"]
        assert cfg.validate() == []

        out_yaml = tmp_path / "saved_schema.yaml"
        save_schema_to_yaml(cfg, out_yaml)
        reloaded = load_schema_from_yaml(out_yaml)
        assert [t.name for t in reloaded.tools] == ["assemble_markush_smiles"]

        _, _, output_model = load_schema_with_models(yaml_path)
        extracted_tools = extract_schema_tools(output_model)
        assert [t.name for t in extracted_tools] == ["assemble_markush_smiles"]

        # Schema hash remains unaffected by tools metadata so existing agents stay compatible
        base_cfg = SchemaConfig(
            name="demo_task",
            fields={"compound_id": FieldSpec(type=str, description="Identifier", required=False)},
            compare_fields=["compound_id"],
            float_tolerance=0.05,
        )
        assert cfg.get_schema_hash() == base_cfg.get_schema_hash()
        assert cfg.get_validation_hash() != base_cfg.get_validation_hash()

    def test_load_real_project_schema_yaml_has_markush_tool(self):
        project_schema = Path("config/schema.yaml")
        if not project_schema.exists():
            pytest.skip("config/schema.yaml not present")
        bundle = load_schema_complete(
            project_schema, instruction_path=Path("config/baseline_instruction.txt")
        )
        tool_names = [t.name for t in extract_schema_tools(bundle.output_model)]
        assert "assemble_markush_smiles" in tool_names
        assert "resolve_iupac_to_smiles" in tool_names


class TestMarkushChemistryTool:
    def test_markush_applicability_predicate(self):
        assert is_markush_applicable("Plain text without attachment points") is False
        assert is_markush_applicable("Scaffold `Cc1nc(N[*:1])s1` with 5a `C[*:1]`") is True
        assert is_markush_applicable("Isotope dummy [2*]Cl") is True

    def test_markush_applicability_filters_coordination_center_dummies(self):
        pytest.importorskip("rdkit")
        coordination_complex = "[O+]#C[*:1](C#[O+])(C#[O+])[c-]1cccc1"
        coordination_doc = (
            '<visual id="Figure_1" type="table">\n'
            "| Chemical Entities | SMILES |\n"
            "| --- | --- |\n"
            f"| Complex | `{coordination_complex}` |\n"
            "</visual>"
        )
        assert is_markush_applicable(coordination_doc) is False

        terminal_doc = (
            '<visual id="Figure_2" type="table">\n'
            "| Chemical Entities | SMILES |\n"
            "| --- | --- |\n"
            "| Fragment | `c1ccc([*:1])cc1` |\n"
            "</visual>"
        )
        assert is_markush_applicable(terminal_doc) is True

        mixed_doc = (
            '<visual id="Figure_3" type="table">\n'
            "| Chemical Entities | SMILES |\n"
            "| --- | --- |\n"
            f"| Complex | `{coordination_complex}` |\n"
            "| Substituent | `c1ccc([*:2])cc1` |\n"
            "</visual>"
        )
        assert is_markush_applicable(mixed_doc) is True

    def test_markush_applicability_filters_attachment_point_roles(self):
        pytest.importorskip("rdkit")
        non_expandable_docs = [
            (
                '<visual id="Figure_10" type="table">\n'
                "| Label | SMILES | Attachment Points |\n"
                "| :--- | :--- | :--- |\n"
                "| Complex | `[O+]#C[*:1](C#[O+])(C#[O+])[c-]1cccc1` | "
                "`[*:1]` = M; `[*:2]` = biomolecule |\n"
                "</visual>"
            ),
            (
                '<visual id="Figure_11" type="table">\n'
                "| Label | SMILES | Attachment Points |\n"
                "| :--- | :--- | :--- |\n"
                "| Metal site | `c1ccc([*:1])cc1` | `[*:1]` = M |\n"
                "</visual>"
            ),
            (
                '<visual id="Figure_11b" type="table">\n'
                "| Label | SMILES | Attachment Points |\n"
                "| :--- | :--- | :--- |\n"
                "| Conjugate | `c1ccc([*:1])cc1` | `[*:1]` = polymer chain |\n"
                "</visual>"
            ),
            (
                '<visual id="Figure_12" type="table">\n'
                "| Label | SMILES | Attachment Points |\n"
                "| :--- | :--- | :--- |\n"
                "| Biomolecule | `c1ccc([*:1])cc1` | `[*:1]` = biomolecule |\n"
                "</visual>"
            ),
            (
                '<visual id="Figure_13" type="table">\n'
                "| Label | SMILES | Attachment Points |\n"
                "| :--- | :--- | :--- |\n"
                "| Peptide | `c1ccc([*:1])cc1` | `[*:1]` = peptide |\n"
                "</visual>"
            ),
        ]
        for doc in non_expandable_docs:
            assert is_markush_applicable(doc) is False

        r_group_doc = (
            '<visual id="Figure_14" type="table">\n'
            "| Label | SMILES | Attachment Points |\n"
            "| :--- | :--- | :--- |\n"
            "| Scaffold | `c1ccc([*:1])cc1` | `[*:1]` = R (C7) |\n"
            "</visual>"
        )
        assert is_markush_applicable(r_group_doc) is True

    def test_markush_applicability_ignores_html_comments(self):
        pytest.importorskip("rdkit")
        doc = (
            "<!-- oracle_notes: mismatch_flagged (dummy [*:1] in comment) -->\n"
            '<visual id="Figure_15" type="table">\n'
            "| Label | SMILES | Attachment Points |\n"
            "| --- | --- | --- |\n"
            "| Tri-substituted | `C[*:1](C)C` | `[*:1]` = M |\n"
            "</visual>"
        )
        assert is_markush_applicable(doc) is False

    def test_assemble_real_acsomega_examples_and_ring_collisions(self):
        Chem = pytest.importorskip("rdkit.Chem")
        scaffold = "Cc1cc2nc(-c3ccc(-c4nnc(N[*:1])s4)cc3)[nH]c2cc1C"

        # Verify against real Kekule GT SMILES from acsomega.2c06142 (including ring numbering
        # collisions 5d, 5e)
        cases = [
            ("5a", {"1": "C[*:1]"}, "N=1N=C(SC1NC)C=2C=CC(=CC2)C3=NC=4C=C(C(=CC4N3)C)C"),
            (
                "5d",
                {"1": "Clc1ccccc1[*:1]"},
                "CC1=CC2=C(C=C1C)N=C(N2)C1=CC=C(C=C1)C1=NN=C(NC2=CC=CC=C2Cl)S1",
            ),
            (
                "5e",
                {"1": "C1CCCCC1[*:1]"},
                "CC1=CC2=C(C=C1C)N=C(N2)C1=CC=C(C=C1)C1=NN=C(NC2CCCCC2)S1",
            ),
        ]
        for cid, subs, gt_smiles in cases:
            assembled, err = assemble_markush_single(scaffold, subs)
            assert err is None, f"Failed for {cid}: {err}"
            assert assembled is not None
            assert "[*" not in assembled
            assert Chem.MolToSmiles(
                Chem.MolFromSmiles(assembled), isomericSmiles=True
            ) == Chem.MolToSmiles(Chem.MolFromSmiles(gt_smiles), isomericSmiles=True)

    def test_assemble_multiple_sites_symmetric_sites_and_hydrogen_capping(self):
        Chem = pytest.importorskip("rdkit.Chem")
        # Two distinct sites + H capping
        smi, err = assemble_markush_single("c1([*:1])ccc([*:2])cc1", {"1": "Cl[*:1]", "2": "H"})
        assert err is None
        assert Chem.MolToSmiles(Chem.MolFromSmiles(smi)) == Chem.MolToSmiles(
            Chem.MolFromSmiles("Clc1ccccc1")
        )

        # Symmetric two occurrences of [*:1]
        sym_smi, sym_err = assemble_markush_single("c1([*:1])ccc([*:1])cc1", {"[*:1]": "C[*:1]"})
        assert sym_err is None
        assert Chem.MolToSmiles(Chem.MolFromSmiles(sym_smi)) == Chem.MolToSmiles(
            Chem.MolFromSmiles("Cc1ccc(C)cc1")
        )

    def test_batch_tool_isolates_errors_per_compound(self):
        pytest.importorskip("rdkit")
        tool = build_markush_assembly_tool()
        raw = tool.invoke(
            {
                "scaffold_smiles": "c1ccccc1[*:1]",
                "items": [
                    {"compound_id": "ok_1", "substituents": {"1": "C[*:1]"}},
                    {"compound_id": "bad_1", "substituents": {"1": "not_valid_smiles[[["}},
                ],
            }
        )
        payload = json.loads(raw)
        assert len(payload["assembled"]) == 1
        assert payload["assembled"][0]["compound_id"] == "ok_1"
        assert len(payload["errors"]) == 1
        assert payload["errors"][0]["compound_id"] == "bad_1"

        # Also accept JSON-stringified substituents/items emitted by Gemini tool calling
        raw_str_args = tool.invoke(
            {
                "scaffold_smiles": "c1ccccc1[*:1]",
                "items": json.dumps([{"compound_id": "5a", "substituents": '{"1": "C[*:1]"}'}]),
            }
        )
        payload_str = json.loads(raw_str_args)
        assert len(payload_str["assembled"]) == 1
        assert payload_str["assembled"][0]["compound_id"] == "5a"
        assert payload_str["errors"] == []


    def test_assemble_markush_preserves_tetrahedral_chirality(self):
        from rdkit import Chem

        from ae.core.schema.domain_tools.chemistry import assemble_markush_single

        scaf = "c1ccc(Cn2c(C3=NN(c4ccccc4)[C@H]([*:1])C3)nc3ccccc32)cc1"
        expected_24 = Chem.MolToSmiles(
            Chem.MolFromSmiles("c1ccc(Cn2c(C3=NN(c4ccccc4)[C@H](c4ccccc4)C3)nc3ccccc32)cc1"),
            isomericSmiles=True,
        )
        expected_28 = Chem.MolToSmiles(
            Chem.MolFromSmiles("c1ccc(Cn2c(C3=NN(c4ccccc4)[C@H](c4ccc(F)cc4)C3)nc3ccccc32)cc1"),
            isomericSmiles=True,
        )

        smi_24, err_24 = assemble_markush_single(scaf, {"1": "c1ccccc1[*:1]"})
        smi_28, err_28 = assemble_markush_single(scaf, {"1": "Fc1ccc([*:1])cc1"})
        assert err_24 is None and smi_24 == expected_24
        assert err_28 is None and smi_28 == expected_28

    def test_markush_policy_hint_enforces_iupac_crosscheck_and_no_dummy_calls(self):
        from ae.core.schema.domain_tools.chemistry import _MARKUSH_POLICY_HINT

        hint_lower = _MARKUSH_POLICY_HINT.lower()
        assert "iupac" in hint_lower
        assert "takes precedence" in hint_lower
        assert "compound_id" in hint_lower and '"test"' in hint_lower

    def test_assemble_markush_batch_returns_rooted_attached_substituents(self):
        pytest.importorskip("rdkit")
        scaf = "c1([*:1])ccc([*:2])cc1"
        res = assemble_markush_batch(
            scaf,
            [
                {
                    "compound_id": "prefix_para",
                    "substituents": {"1": "[*:1]c1ccc(F)cc1", "2": "H"},
                },
                {
                    "compound_id": "suffix_meta_regression",
                    "substituents": {"1": "c1ccc(F)cc1[*:1]", "2": "H"},
                },
                {
                    "compound_id": "heterocycle",
                    "substituents": {"1": "c1ccncc1[*:1]", "2": "H"},
                },
                {
                    "compound_id": "linker",
                    "substituents": {"1": "Fc1ccc(C[*:1])cc1", "2": "H"},
                },
                {
                    "compound_id": "branched_aliphatic",
                    "substituents": {"1": "CC(C)[*:1]", "2": "H"},
                },
                {
                    "compound_id": "unmapped_dummy",
                    "substituents": {"[*:1]": "*c1ccc(F)cc1", "2": "H"},
                },
            ],
        )
        assert res["errors"] == []
        by_cid = {item["compound_id"]: item for item in res["assembled"]}

        assert by_cid["prefix_para"]["attached_substituents"] == {
            "1": "[*:1]c1ccc(F)cc1",
            "2": "H",
        }
        # Suffix placement on 6-membered ring shifts attachment to meta relative to F
        assert by_cid["suffix_meta_regression"]["attached_substituents"] == {
            "1": "[*:1]c1cccc(F)c1",
            "2": "H",
        }
        assert (
            by_cid["suffix_meta_regression"]["attached_substituents"]["1"]
            != by_cid["prefix_para"]["attached_substituents"]["1"]
        )
        assert by_cid["heterocycle"]["attached_substituents"] == {
            "1": "[*:1]c1cccnc1",
            "2": "H",
        }
        assert by_cid["linker"]["attached_substituents"] == {
            "1": "[*:1]Cc1ccc(F)cc1",
            "2": "H",
        }
        assert by_cid["branched_aliphatic"]["attached_substituents"] == {
            "1": "[*:1]C(C)C",
            "2": "H",
        }
        assert by_cid["unmapped_dummy"]["attached_substituents"] == {
            "1": "[*:1]c1ccc(F)cc1",
            "2": "H",
        }

    def test_markush_prefix_guidance_phase1_alignment_and_single_backward_compat(self):
        from ae.core.schema.domain_tools.chemistry import (
            _CHEMISTRY_STRUCTURED_HINT,
            _MARKUSH_POLICY_HINT,
            MarkushItemInput,
        )

        # Prefix format & cycle rule in policy hint and field schema (no suffix example)
        assert '{"1": "[*:1]C"}' in _MARKUSH_POLICY_HINT
        assert '{"1": "C[*:1]"}' not in _MARKUSH_POLICY_HINT
        hint_lower = _MARKUSH_POLICY_HINT.lower()
        assert "prefix" in hint_lower
        assert "ring-closing" in hint_lower or "closing digit" in hint_lower
        assert "attached_substituents" in _MARKUSH_POLICY_HINT
        assert "(variable ring position)" in _MARKUSH_POLICY_HINT
        assert "degree >= 2" in _MARKUSH_POLICY_HINT
        assert "attached_substituents" in _CHEMISTRY_STRUCTURED_HINT

        subs_desc = MarkushItemInput.model_fields["substituents"].description or ""
        assert "[*:1]C" in subs_desc
        assert "C[*:1]" not in subs_desc

        # Backward compatibility: assemble_markush_single returns a 2-tuple (smiles, error)
        pytest.importorskip("rdkit")
        single_res = assemble_markush_single("c1ccccc1[*:1]", {"1": "[*:1]C"})
        assert isinstance(single_res, tuple) and len(single_res) == 2
        smi, err = single_res
        assert err is None and smi == "Cc1ccccc1"

    def test_bracketless_hydrogen_substituent_and_formula_heteroatom_counts(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import _is_hydrogen_substituent

        for token in ("[*:2]H", "H[*:2]", "[2*]H", "H[2*]", " [*:2] h "):
            assert _is_hydrogen_substituent(token, 2) is True
        assert _is_hydrogen_substituent("[*:2]C", 2) is False

        res = assemble_markush_batch(
            "c1([*:1])ccc([*:2])cc1",
            [
                {"compound_id": "hc", "substituents": {"1": "H[*:1]", "2": "[*:2]H"}},
                {"compound_id": "cl_n", "substituents": {"1": "[*:1]Cl", "2": "[*:2]N"}},
            ],
        )
        assert res["errors"] == []
        by_cid = {item["compound_id"]: item for item in res["assembled"]}
        assert by_cid["hc"]["molecular_formula"] == "C6H6"
        assert by_cid["hc"]["heteroatom_counts"] == {}
        assert by_cid["cl_n"]["molecular_formula"] == "C6H6ClN"
        assert by_cid["cl_n"]["heteroatom_counts"] == {"Cl": 1, "N": 1}
        assert list(by_cid["cl_n"]["heteroatom_counts"].keys()) == ["Cl", "N"]

    def test_ensure_java_in_path_respects_which_and_falls_back_to_local_jre(
        self, tmp_path: Path, monkeypatch
    ):
        from ae.core.schema.domain_tools import chemistry

        # 1. When shutil.which('java') already succeeds, PATH is untouched
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setattr(chemistry.shutil, "which", lambda _cmd: "/mock/java")
        assert chemistry._ensure_java_in_path() == "/mock/java"
        assert chemistry.os.environ["PATH"] == "/usr/bin"

        # 2. When shutil.which('java') is None initially, prepend fallback bin dir
        fake_home = tmp_path / "home"
        java_bin = fake_home / ".local" / "bin" / "java"
        java_bin.parent.mkdir(parents=True)
        java_bin.write_text("#!/bin/sh\necho java\n", encoding="utf-8")
        java_bin.chmod(0o755)

        monkeypatch.setattr(chemistry.Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setattr(
            chemistry.shutil,
            "which",
            lambda cmd: str(java_bin)
            if cmd == "java" and str(java_bin.parent) in chemistry.os.environ.get("PATH", "")
            else None,
        )
        resolved = chemistry._ensure_java_in_path()
        assert resolved == str(java_bin)
        assert chemistry.os.environ["PATH"].startswith(str(java_bin.parent))

    def test_opsin_runner_timeout_preserves_tmp_fpath_until_worker_exits_and_no_hardcoded_dicts(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import inspect
        import sys
        import threading
        import time
        import types

        from ae.core.schema.domain_tools import chemistry, opsin_runner

        # R7 invariant: zero EDTA/DOTA dictionaries in opsin_runner or domain_tools.chemistry
        runner_src = inspect.getsource(opsin_runner)
        chem_src = inspect.getsource(chemistry)
        for forbidden in ("EDTA", "DOTA"):
            assert forbidden not in runner_src
            assert forbidden not in chem_src

        chemistry._IUPAC_CACHE.clear()
        chemistry._IUPAC_NEGATIVE_CACHE.clear()
        monkeypatch.setattr(
            "ae.core.schema.domain_tools.chemistry.shutil.which", lambda _cmd: "/usr/bin/java"
        )

        worker_started = threading.Event()
        allow_worker_exit = threading.Event()
        seen_tmp_paths: list[str] = []

        def _slow_py2opsin(names, tmp_fpath=None):
            if tmp_fpath:
                seen_tmp_paths.append(tmp_fpath)
            worker_started.set()
            allow_worker_exit.wait(timeout=2.0)
            return ["CCO" for _ in names]

        monkeypatch.setitem(
            sys.modules, "py2opsin", types.SimpleNamespace(py2opsin=_slow_py2opsin)
        )

        try:
            res = chemistry.resolve_iupac_batch(["ethanol"], timeout_s=0.03)
            assert res["resolved"] == []
            assert "timed out" in res["errors"][0]["error"]
            assert worker_started.is_set()
            assert len(seen_tmp_paths) == 1
            tmp_file = Path(seen_tmp_paths[0])

            # Critical race fix: tmp_fpath MUST still exist while slow worker is running
            assert tmp_file.exists() is True

            # Once worker finishes, its finally block deletes tmp_fpath
            allow_worker_exit.set()
            deadline = time.monotonic() + 2.0
            while tmp_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert tmp_file.exists() is False
        finally:
            allow_worker_exit.set()
            chemistry._IUPAC_CACHE.clear()
            chemistry._IUPAC_NEGATIVE_CACHE.clear()

    def test_resolve_iupac_batch_concurrent_calls_and_semaphore(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import sys
        import threading
        import time
        import types
        from concurrent.futures import ThreadPoolExecutor

        from ae.core.schema.domain_tools import chemistry

        chemistry._IUPAC_CACHE.clear()
        chemistry._IUPAC_NEGATIVE_CACHE.clear()
        monkeypatch.setattr(
            "ae.core.schema.domain_tools.chemistry.shutil.which", lambda _cmd: "/usr/bin/java"
        )
        monkeypatch.setattr(chemistry, "_OPSIN_SEMAPHORE", threading.Semaphore(2))

        active = 0
        max_active = 0
        seen_paths: list[str] = []
        lock = threading.Lock()

        def _concurrent_py2opsin(names, tmp_fpath=None):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                if tmp_fpath:
                    seen_paths.append(tmp_fpath)
                    assert Path(tmp_fpath).exists()
            time.sleep(0.03)
            with lock:
                active -= 1
            return ["CC" for _ in names]

        monkeypatch.setitem(
            sys.modules, "py2opsin", types.SimpleNamespace(py2opsin=_concurrent_py2opsin)
        )

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                outs = list(
                    pool.map(lambda i: chemistry.resolve_iupac_batch([f"alkane_{i}"]), range(4))
                )
            assert all(len(out["resolved"]) == 1 for out in outs)
            assert len(seen_paths) == 4 and len(set(seen_paths)) == 4
            assert max_active <= 2
            assert all(not Path(p).exists() for p in seen_paths)
        finally:
            chemistry._IUPAC_CACHE.clear()
            chemistry._IUPAC_NEGATIVE_CACHE.clear()

    def test_resolve_iupac_batch_lru_eviction_bounds_positive_and_negative_caches(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import sys
        import types
        from collections import OrderedDict

        from ae.core.schema.domain_tools import chemistry

        calls: list[list[str]] = []

        def _fake_py2opsin(names, tmp_fpath=None):
            calls.append(list(names))
            # Non-SMILES tokens exercise negative cache path even with RDKit installed
            return [f"NOT_SMILES_{n}" for n in names]

        monkeypatch.setattr(
            "ae.core.schema.domain_tools.chemistry.shutil.which", lambda _cmd: "/usr/bin/java"
        )
        monkeypatch.setitem(
            sys.modules, "py2opsin", types.SimpleNamespace(py2opsin=_fake_py2opsin)
        )
        monkeypatch.setattr(chemistry, "_IUPAC_CACHE_MAX_SIZE", 2)
        monkeypatch.setattr(chemistry, "_IUPAC_CACHE", OrderedDict())
        monkeypatch.setattr(chemistry, "_IUPAC_NEGATIVE_CACHE", OrderedDict())

        chemistry.resolve_iupac_batch(["item_a"])
        chemistry.resolve_iupac_batch(["item_b"])
        chemistry.resolve_iupac_batch(["item_c"])
        assert len(calls) == 3
        chemistry.resolve_iupac_batch(["item_a"])
        assert len(calls) == 4


class TestDemetallationCoordinationTool:
    MAG3 = "O=C(O)C[N]1C(=O)C[N]2C(=O)C[N]3C(=O)C[S][Tc-]132=[O]"
    MIBI = (
        "COC(C)(C)C[N+]#[C][Tc+]([C]#[N+]CC(C)(C)OC)([C]#[N+]CC(C)(C)OC)"
        "([C]#[N+]CC(C)(C)OC)([C]#[N+]CC(C)(C)OC)[C]#[N+]CC(C)(C)OC"
    )
    COMPLEX_3B = (
        "CCOCCP(CCOCC)CCP(CCOCC)CCOCC.CCOCCP(CCOCC)CCP(CCOCC)CCOCC."
        "[O-2].[O-2].[Tc+5]"
    )
    COMPLEX_9B = (
        "[O+]#[C-]->[*+:1]12(<-[C-]#[O+])(<-[C-]#[O+])<-S3CCS->1CCS->2CC3"
    )
    COMPLEX_3E = "CCN(C1=[SH][Tc]2(#[N])([S]1)[S]C(N(CC)C(C)(C)OC)=[SH]2)C(C)(C)OC"
    COMPLEX_4A = (
        "CC1=N(O)Tc(=O)(N(O)=C1C(C)(C)N1CC(C)(C)CN(C2(C)C)Tc=O)(N2)1"
    )
    COMPLEX_9F = (
        "COC(=O)C1C(c2ccc(-[c-]3cccc3)cc2)CC2CCC1N2C."
        "[C-]#[O+].[C-]#[O+].[C-]#[O+].[Tc+]"
    )
    RE_NHC = (
        "Cc1c(C)n(C)[c](=[Re+](=[O])(=[O])"
        "(=[c]2n(C)c(C)c(C)n2C)(=[c]2n(C)c(C)c(C)n2C)"
        "=[c]2n(C)c(C)c(C)n2C)n1C"
    )
    HBED_DATIVE = (
        "O=C1C[N]23CC[N]45CC(=O)[O-]->[Ga+3]"
        "<-2<-4(<-[O-]1)(<-[O-]c1ccccc1C3)<-[O-]c1ccccc1C5"
    )
    HBED_COVALENT = (
        "O=C1C[N]23CC[N]45CC(=O)[O-][Ga+3]24"
        "([O-]1)([O-]c1ccccc1C3)[O-]c1ccccc1C5"
    )
    HBED_PRESERVE = (
        "O=C([O-])CN(CCN(CC(=O)[O-])Cc1ccccc1[O-])Cc1ccccc1[O-]"
    )
    HBED_PROTONATE = (
        "O=C(O)CN(CCN(CC(=O)O)Cc1ccccc1O)Cc1ccccc1O"
    )
    PLED_DATIVE = (
        "Cc1c2[O-]->[Ga+3]345678<-[O-]C(=O)C[N]->3"
        "(CC[N]->4(CC(=O)[O-]->5)Cc3c(CO)c[n]->6c(C)c3[O-]->7)"
        "Cc2c(CO)c[n]->81"
    )
    PLED_COVALENT = (
        "Cc1c2[O-][Ga+3]345678[O-]C(=O)C[N]3"
        "(CC[N]4(CC(=O)[O-]5)Cc3c(CO)c[n]6c(C)c3[O-]7)"
        "Cc2c(CO)c[n]18"
    )
    PLED_PRESERVE = (
        "Cc1ncc(CO)c(CN(CCN(CC(=O)[O-])Cc2c(CO)cnc(C)c2[O-])"
        "CC(=O)[O-])c1[O-]"
    )
    PLED_PROTONATE = (
        "Cc1ncc(CO)c(CN(CCN(CC(=O)O)Cc2c(CO)cnc(C)c2O)CC(=O)O)c1O"
    )
    DOTA_DATIVE = (
        "O=C1C[N]23->[Ga+3]45678(<-[O-]1)<-[O-]C(=O)C[N]->4(CC2)"
        "CC[N]->5(CC(=O)[O-]->6)CC[N]->7(CC(=O)[O-]->8)CC3"
    )
    DOTA_COVALENT = (
        "O=C1C[N]23[Ga+3]45678([O-]1)[O-]C(=O)C[N]4(CC2)"
        "CC[N]5(CC(=O)[O-]6)CC[N]7(CC(=O)[O-]8)CC3"
    )
    DOTA_PRESERVE = (
        "O=C([O-])CN1CCN(CC(=O)[O-])CCN(CC(=O)[O-])"
        "CCN(CC(=O)[O-])CC1"
    )
    DOTA_PROTONATE = (
        "O=C(O)CN1CCN(CC(=O)O)CCN(CC(=O)O)CCN(CC(=O)O)CC1"
    )
    NOTA_DATIVE = (
        "O=C1C[N]23->[Ga+3]456(<-[O-]1)<-[O-]C(=O)C[N]->4(CC2)"
        "CC[N]->5(CC(=O)[O-]->6)CC3"
    )
    NOTA_COVALENT = (
        "O=C1C[N]23[Ga+3]456([O-]1)[O-]C(=O)C[N]4(CC2)"
        "CC[N]5(CC(=O)[O-]6)CC3"
    )
    NOTA_PRESERVE = (
        "O=C([O-])CN1CCN(CC(=O)[O-])CCN(CC(=O)[O-])CC1"
    )
    NOTA_PROTONATE = "O=C(O)CN1CCN(CC(=O)O)CCN(CC(=O)O)CC1"

    @staticmethod
    def _assert_clean_demetallation_output(smiles: str, *, forbidden_metal: str = "Ga") -> None:
        pytest.importorskip("rdkit")
        from rdkit import Chem

        assert isinstance(smiles, str) and smiles
        assert forbidden_metal not in smiles
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        assert raw is not None
        # Full sanitization including kekulization/aromaticity and valence checks.
        Chem.SanitizeMol(raw)
        assert all(atom.GetNumRadicalElectrons() == 0 for atom in raw.GetAtoms())

    def test_real_abram2006_examples(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        # MAG3
        mag3 = demetallate_coordination_smiles(self.MAG3)
        assert mag3["status"] == "ok"
        assert mag3["smiles"] == (
            "O=C(O)C[N-]C(=O)C[N-]C(=O)C[N-]C(=O)C[S-].[O-2]"
        )
        assert mag3["removed_metals"] == ["Tc"]

        # MIBI: six isocyanide ligands restored as C- - N+ triple bonds
        mibi = demetallate_coordination_smiles(self.MIBI)
        assert mibi["status"] == "ok"
        parts = mibi["smiles"].split(".")
        assert len(parts) == 6
        assert all(p == "[C-]#[N+]CC(C)(C)OC" for p in parts)

        # 3B: separate [Tc+5] removed, organic/oxide fragments retained
        b3 = demetallate_coordination_smiles(self.COMPLEX_3B)
        assert b3["status"] == "ok"
        assert "Tc" not in b3["smiles"]
        assert b3["smiles"].count("[O-2]") == 2
        assert b3["removed_metals"] == ["Tc"]

        # 9B: dummy metal [*+:1] with DATIVE bonds removed
        b9 = demetallate_coordination_smiles(self.COMPLEX_9B)
        assert b9["status"] == "ok"
        assert b9["smiles"] == (
            "C1CSCCSCCS1.[C-]#[O+].[C-]#[O+].[C-]#[O+]"
        )

        # 3E: nitrido [N-3] and two dithiocarbamate ligands with thione normalization
        e3 = demetallate_coordination_smiles(self.COMPLEX_3E)
        assert e3["status"] == "ok"
        assert "thione_proton_normalization" in e3["warnings"]
        frags = e3["smiles"].split(".")
        assert frags.count("CCN(C(=S)[S-])C(C)(C)OC") == 2
        assert "[N-3]" in frags

        # 4A: two bare Tc (bracket-repaired) -> strict ambiguous, not ok
        a4 = demetallate_coordination_smiles(self.COMPLEX_4A)
        assert a4["status"] == "ambiguous"
        assert a4["smiles"] is None
        assert "multiple_metal_centers" in a4["warnings"]

        # 9F: separate [Tc+] removed, Cp aromatic anion warning preserved
        f9 = demetallate_coordination_smiles(self.COMPLEX_9F)
        assert f9["status"] == "ok"
        assert "aromatic_anion_charge_delocalization" in f9["warnings"]
        assert "Tc" not in f9["smiles"]
        assert "[c-]" in f9["smiles"]

        # Re-NHC carbene: unsupported graph, do not guess
        nhc = demetallate_coordination_smiles(self.RE_NHC)
        assert nhc["status"] == "unsupported_graph"
        assert nhc["smiles"] is None
        assert "carbene_or_aromatic_metal_bond" in nhc["warnings"]

    def test_demetallation_idempotent_invalid_and_cache_copy_safe(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        first = demetallate_coordination_smiles(self.MAG3)
        assert first["status"] == "ok"
        second = demetallate_coordination_smiles(first["smiles"])
        assert second["status"] in {"already_demetallated", "no_metal"}
        assert second["smiles"] == first["smiles"]
        assert second["removed_metals"] == []

        # Mutating returned dict/lists must not leak into the LRU cache
        first["warnings"].append("MUTATED")
        first["removed_metals"].append("MUTATED")
        third = demetallate_coordination_smiles(self.MAG3)
        assert third["warnings"] == []
        assert third["removed_metals"] == ["Tc"]

        invalid = demetallate_coordination_smiles("C(C)(C)(C)(C)C")
        assert invalid["status"] == "invalid_smiles"
        assert invalid["smiles"] is None

        ordinary_markush = demetallate_coordination_smiles("c1ccc([*:1])cc1")
        assert ordinary_markush["status"] == "unsupported_graph"
        assert ordinary_markush["smiles"] is None
        assert "[*:1]" in (ordinary_markush["candidate_smiles"] or "")

    def test_phosphine_and_thioether_proton_normalization(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        phosphine = demetallate_coordination_smiles(
            "CCOCC[PH]1(CCOCC)CC[PH](CCOCC)(CCOCC)[Tc+]12(=[O])(=[O])"
            "[PH](CCOCC)(CCOCC)CC[PH]2(CCOCC)CCOCC"
        )
        assert phosphine["status"] == "ok"
        assert phosphine["smiles"] == (
            "CCOCCP(CCOCC)CCP(CCOCC)CCOCC."
            "CCOCCP(CCOCC)CCP(CCOCC)CCOCC.[O-2].[O-2]"
        )
        assert "[PH-]" not in phosphine["smiles"]

        thioether = demetallate_coordination_smiles(
            "[O+]#[C-]->[Tc+]12(<-[C-]#[O+])(<-[C-]#[O+])"
            "[SH]3CC[SH]1CC[SH]2CC3"
        )
        assert thioether["status"] == "ok"
        assert thioether["smiles"] == "C1CSCCSCCS1.[C-]#[O+].[C-]#[O+].[C-]#[O+]"
        assert "[SH-]" not in thioether["smiles"]

    def test_cationic_sigma_donor_valence_normalization(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        cases = [
            (
                "CC1=[N+]([O-])[Tc]23(=[O])[N](CC(C)(C)C[N]2C(C)(C)C(C)=[N+]3O)"
                "C1(C)C",
                "CC(=N[O-])C(C)(C)[N-]CC(C)(C)C[N-]C(C)(C)C(C)=NO.[O-2]",
            ),
            (
                "COc1ccccc1N1CCN(CC[N+]23CC[S][Tc-]24(=[O])[S]CC[N]4C(=O)C3)CC1",
                "COc1ccccc1N1CCN(CCN(CC[S-])CC(=O)[N-]CC[S-])CC1.[O-2]",
            ),
            (
                "CN1C2CCC1C(COC(=O)CC[S+]1CC[S+](C)[Tc]1(C#[O+])(C#[O+])(C#[O+])Cl)"
                "C(c1ccc(F)cc1)C2",
                "CSCCSCCC(=O)OCC1C(c2ccc(F)cc2)CC2CCC1N2C."
                "[C-]#[O+].[C-]#[O+].[C-]#[O+].[Cl-]",
            ),
        ]
        for smiles, expected in cases:
            result = demetallate_coordination_smiles(smiles)
            assert result["status"] == "ok"
            assert result["smiles"] == expected

    def test_cyclopentadienyl_anion_and_nhc_carbene(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        dummy_cp = demetallate_coordination_smiles(
            "[O+]#C[*:1](C#[O+])(C#[O+])[c-]1cccc1"
        )
        assert dummy_cp["status"] == "ok"
        assert dummy_cp["smiles"] == (
            "[C-]#[O+].[C-]#[O+].[C-]#[O+].c1cc[cH-]c1"
        )
        assert "aromatic_anion_charge_delocalization" in dummy_cp["warnings"]

        re_cp = demetallate_coordination_smiles(
            "COC(=O)[C@@H]1[C@@H](c2ccc(-c3ccc[c]3[Re]"
            "(<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+])cc2)"
            "C[C@@H]2CC[C@@H]1N2C",
            isomeric=False,
        )
        assert re_cp["status"] == "ok"
        assert re_cp["smiles"] == (
            "COC(=O)C1C(c2ccc(-c3ccc[cH-]3)cc2)CC2CCC1N2C."
            "[C-]#[O+].[C-]#[O+].[C-]#[O+]"
        )
        assert "aromatic_anion_charge_delocalization" in re_cp["warnings"]

        nhc = demetallate_coordination_smiles(self.RE_NHC)
        assert nhc["status"] == "unsupported_graph"
        assert "carbene_or_aromatic_metal_bond" in nhc["warnings"]

    def test_dative_quaternary_nitrogen_charge_normalization(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        complex_3c = (
            "COCCC[P](CCCOC)(CCCOC)->[Tc+3]123(<-[O-]C4=C(C=[N]->1(C)CC"
            "[N]->2(C)=CC1=C([O-]->3)C(C)(C)OC1(C)C)C(C)(C)OC4(C)C)"
            "<-[P](CCCOC)(CCCOC)CCCOC"
        )
        result = demetallate_coordination_smiles(complex_3c)
        assert result["status"] == "ok"
        assert result["smiles"] is not None
        assert (
            "C[N+](=CC1=C([O-])C(C)(C)OC1(C)C)CC[N+](C)=CC1=C([O-])C(C)(C)OC1(C)C"
            in result["smiles"]
        )
        assert "donor_charge_normalization" in result["warnings"]

    def test_disconnected_cyclopentadienyl_fragment_normalization(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        cases = [
            "[O+]#[C-][*:1]([C-]#[O+])([C-]#[O+]).c1cccc1",
            "[O+]#[C-][Tc]([C-]#[O+])([C-]#[O+]).c1cccc1",
            "[O+]#[C-]->[Re+](<-[C-]#[O+])(<-[C-]#[O+]).c1cccc1",
        ]
        for smiles in cases:
            result = demetallate_coordination_smiles(smiles)
            assert result["status"] == "ok", result
            assert result["smiles"] is not None
            assert "c1cc[cH-]c1" in result["smiles"]
            assert "aromatic_anion_charge_delocalization" in result["warnings"]

        # Without a coordination/metal context, c1cccc1 remains an invalid SMILES.
        invalid = demetallate_coordination_smiles("c1cccc1")
        assert invalid["status"] == "invalid_smiles"

    def test_salt_counterions_preserved_and_explicit_target_metal_respected(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        sodium_complex = "O=C(O[Na])C[S][Tc](=[O])([S]CC(=O)O[Na])"
        result = demetallate_coordination_smiles(sodium_complex)
        assert result["status"] == "ok"
        assert "Tc" not in result["smiles"]
        assert result["smiles"].count("Na") == 2
        assert result["removed_metals"] == ["Tc"]

        already_demetallated = (
            "C=C(C[S-])[N-]CC(=O)[N-]CC(=O)[N-]CC(=O)[O-].[Na+].[Na+].[O-2]"
        )
        preserved = demetallate_coordination_smiles(already_demetallated)
        assert preserved["status"] in {"no_metal", "already_demetallated"}
        assert preserved["smiles"] == already_demetallated
        assert preserved["removed_metals"] == []

        # An explicit target_metal (even a salt counterion) is still honored.
        explicit = demetallate_coordination_smiles("O=C(O[Na])C", target_metal="Na")
        assert explicit["status"] == "ok"
        assert explicit["removed_metals"] == ["Na"]
        assert "Na" not in explicit["smiles"]

    def test_dummy_metal_degree_and_terminal_markush_rejected(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        unresolved = demetallate_coordination_smiles(
            "CN1C2CCC1C(COC(=O)CC[S+]1CC[S+](C)[*:1]1(C#[O+])(C#[O+])(C#[O+])"
            "[*:2])C(c1ccc(F)cc1)C2"
        )
        assert unresolved["status"] == "unsupported_graph"
        assert unresolved["smiles"] is None
        assert "*:2" in (unresolved["error"] or "")
        assert "[*:2]" in (unresolved["candidate_smiles"] or "")

    def test_demetallation_batch_tool_and_json_coercion(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import (
            DemetallateBatchInput,
            build_demetallation_tool,
            demetallate_batch,
        )

        direct = demetallate_batch(
            [
                {"compound_id": "mag3", "smiles": self.MAG3},
                {"compound_id": "bad", "smiles": "C(C)(C)(C)(C)C"},
            ]
        )
        assert set(direct.keys()) == {"resolved", "errors"}
        assert len(direct["resolved"]) == 1
        assert direct["resolved"][0]["compound_id"] == "mag3"
        assert direct["errors"][0]["compound_id"] == "bad"

        tool = build_demetallation_tool()
        raw = tool.invoke(
            {
                "items": [
                    {"compound_id": "mag3", "smiles": self.MAG3},
                    {"compound_id": "nhc", "smiles": self.RE_NHC},
                ]
            }
        )
        payload = json.loads(raw)
        assert set(payload.keys()) == {"resolved", "errors"}
        assert payload["resolved"][0]["compound_id"] == "mag3"
        assert payload["errors"][0]["compound_id"] == "nhc"

        # JSON-stringified items and item smiles are coerced
        parsed = DemetallateBatchInput(
            items=json.dumps(
                [{"compound_id": "9b", "smiles": json.dumps(self.COMPLEX_9B)}]
            )
        )
        assert parsed.items[0].compound_id == "9b"
        assert parsed.items[0].smiles == self.COMPLEX_9B
        raw_str = tool.invoke(
            {
                "items": json.dumps(
                    [{"compound_id": "9b", "smiles": self.COMPLEX_9B}]
                )
            }
        )
        payload_str = json.loads(raw_str)
        assert set(payload_str.keys()) == {"resolved", "errors"}
        assert payload_str["resolved"][0]["compound_id"] == "9b"
        assert payload_str["errors"] == []

    @pytest.mark.parametrize(
        ("complex_smiles", "expected"),
        [
            ("c1ccccn1[Ga](Cl)(Cl)Cl", "[Cl-].[Cl-].[Cl-].c1ccncc1"),
            ("c1ccccn1->[Ga+3](Cl)(Cl)Cl", "[Cl-].[Cl-].[Cl-].c1ccncc1"),
            ("c1c[nH]cn1[Ga](Cl)(Cl)Cl", "[Cl-].[Cl-].[Cl-].c1c[nH]cn1"),
            (
                "c1c[nH]cn1->[Ga+3](Cl)(Cl)Cl",
                "[Cl-].[Cl-].[Cl-].c1c[nH]cn1",
            ),
            ("[Ga+2]1n2ccccc2-c2ccccn21", "c1ccc(-c2ccccn2)nc1"),
            (
                "c1cn([Ga+2]2)c3c(c1)ccc1cccn2c13",
                "c1cnc2c(c1)ccc1cccnc12",
            ),
        ],
    )
    def test_heteroaromatic_l_donors_restored_without_extra_h(
        self, complex_smiles, expected
    ):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        result = demetallate_coordination_smiles(complex_smiles)
        assert result["status"] == "ok", result
        assert result["smiles"] == expected
        assert result["removed_metals"] == ["Ga"]
        self._assert_clean_demetallation_output(result["smiles"])

    @pytest.mark.parametrize("metal", ["Ga", "In", "Al", "Bi", "Sn"])
    def test_post_transition_metals_are_classified_and_removed(self, metal):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        complex_smiles = f"c1ccccn1[{metal}](Cl)(Cl)Cl"
        result = demetallate_coordination_smiles(complex_smiles)
        assert result["status"] == "ok", result
        assert result["smiles"] == "[Cl-].[Cl-].[Cl-].c1ccncc1"
        assert result["removed_metals"] == [metal]
        self._assert_clean_demetallation_output(
            result["smiles"], forbidden_metal=metal
        )

    @pytest.mark.parametrize(
        ("complex_smiles", "preserve_expected", "protonate_expected"),
        [
            (
                "[O-]1C(=O)c2ccccn2[Ga+2]1",
                "O=C([O-])c1ccccn1",
                "O=C(O)c1ccccn1",
            ),
            (
                "[O-]1C(=O)c2ccccn2->[Ga+2]1",
                "O=C([O-])c1ccccn1",
                "O=C(O)c1ccccn1",
            ),
            (
                "[O-]1c2ccccc2-c2ccccn2[Ga+2]1",
                "[O-]c1ccccc1-c1ccccn1",
                "Oc1ccccc1-c1ccccn1",
            ),
            (
                "[O-]1c2ccccc2-c2ccccn2->[Ga+2]1",
                "[O-]c1ccccc1-c1ccccn1",
                "Oc1ccccc1-c1ccccn1",
            ),
            (HBED_DATIVE, HBED_PRESERVE, HBED_PROTONATE),
            (HBED_COVALENT, HBED_PRESERVE, HBED_PROTONATE),
            (PLED_DATIVE, PLED_PRESERVE, PLED_PROTONATE),
            (PLED_COVALENT, PLED_PRESERVE, PLED_PROTONATE),
            (DOTA_DATIVE, DOTA_PRESERVE, DOTA_PROTONATE),
            (DOTA_COVALENT, DOTA_PRESERVE, DOTA_PROTONATE),
            (NOTA_DATIVE, NOTA_PRESERVE, NOTA_PROTONATE),
            (NOTA_COVALENT, NOTA_PRESERVE, NOTA_PROTONATE),
        ],
    )
    def test_chelate_complexes_restore_correct_ligand_forms(
        self, complex_smiles, preserve_expected, protonate_expected
    ):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        preserved = demetallate_coordination_smiles(complex_smiles)
        assert preserved["status"] == "ok", preserved
        assert preserved["smiles"] == preserve_expected
        assert preserved["removed_metals"] == ["Ga"]
        self._assert_clean_demetallation_output(preserved["smiles"])

        protonated = demetallate_coordination_smiles(
            complex_smiles, x_donor_protonation="protonate"
        )
        assert protonated["status"] == "ok", protonated
        assert protonated["smiles"] == protonate_expected
        self._assert_clean_demetallation_output(protonated["smiles"])

    @pytest.mark.parametrize(
        ("complex_smiles", "preserve_expected", "protonate_expected"),
        [
            ("CC(=O)[O-]->[Ga+2]", "CC(=O)[O-]", "CC(=O)O"),
            ("CC(=O)[O-][Ga+2]", "CC(=O)[O-]", "CC(=O)O"),
            (
                "CC(=O)O[Ga](Cl)(Cl)Cl",
                "CC(=O)[O-].[Cl-].[Cl-].[Cl-]",
                "CC(=O)O.[Cl-].[Cl-].[Cl-]",
            ),
            ("c1ccccc1[O-][Ga+2]", "[O-]c1ccccc1", "Oc1ccccc1"),
            ("C[S-][Ga+2]", "C[S-]", "CS"),
            (
                "CC(=O)[N-](C)[Ga+2]",
                "C[N-]C(C)=O",
                "CNC(C)=O",
            ),
            (
                "CC(=O)N([O-])[Ga+2]",
                "CC(=O)[N-][O-]",
                "CC(=O)NO",
            ),
            ("[Cl-][Ga+2]", "[Cl-]", "[Cl-]"),
            (
                "c1cn([Ga](Cl)(Cl)Cl)cn1",
                "[Cl-].[Cl-].[Cl-].c1c[n-]cn1",
                "[Cl-].[Cl-].[Cl-].c1c[nH]cn1",
            ),
            (
                "c1cn(->[Ga+3](Cl)(Cl)Cl)cn1",
                "[Cl-].[Cl-].[Cl-].c1c[n-]cn1",
                "[Cl-].[Cl-].[Cl-].c1c[nH]cn1",
            ),
        ],
    )
    def test_x_donor_preserve_and_protonate_modes(
        self, complex_smiles, preserve_expected, protonate_expected
    ):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        preserved = demetallate_coordination_smiles(complex_smiles)
        assert preserved["status"] == "ok", preserved
        assert preserved["smiles"] == preserve_expected
        self._assert_clean_demetallation_output(preserved["smiles"])

        protonated = demetallate_coordination_smiles(
            complex_smiles, x_donor_protonation="protonate"
        )
        assert protonated["status"] == "ok", protonated
        assert protonated["smiles"] == protonate_expected
        self._assert_clean_demetallation_output(protonated["smiles"])

    def test_demetallation_policy_cache_and_invalid_protonation_mode(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        complex_smiles = "CC(=O)[O-]->[Ga+2]"
        preserve = demetallate_coordination_smiles(complex_smiles)
        protonate = demetallate_coordination_smiles(
            complex_smiles, x_donor_protonation="protonate"
        )
        preserve_again = demetallate_coordination_smiles(
            complex_smiles, x_donor_protonation="preserve"
        )
        assert preserve["smiles"] == "CC(=O)[O-]"
        assert protonate["smiles"] == "CC(=O)O"
        assert preserve_again["smiles"] == "CC(=O)[O-]"

        preserve["smiles"] = "MUTATED"
        assert (
            demetallate_coordination_smiles(complex_smiles)["smiles"]
            == "CC(=O)[O-]"
        )

        invalid = demetallate_coordination_smiles(
            complex_smiles, x_donor_protonation="invalid"
        )
        assert invalid["status"] == "invalid_smiles"
        assert invalid["smiles"] is None

    def test_strip_inorganic_fragments_policy_and_multifragment_safety(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

        complex_smiles = "c1ccccn1->[Ga+3](Cl)(Cl)Cl"
        default = demetallate_coordination_smiles(complex_smiles)
        assert default["smiles"] == "[Cl-].[Cl-].[Cl-].c1ccncc1"
        assert "inorganic_fragments_stripped" not in default["warnings"]

        stripped = demetallate_coordination_smiles(
            complex_smiles, strip_inorganic_fragments=True
        )
        assert stripped["status"] == "ok"
        assert stripped["smiles"] == "c1ccncc1"
        assert "inorganic_fragments_stripped" in stripped["warnings"]
        self._assert_clean_demetallation_output(stripped["smiles"])

        # Target organic ligand is kept while inorganic oxide fragments are removed.
        multifragment = (
            "[O-]c1ccccc1-c1ccccn1.[O-2].[Ga+3]"
        )
        multifragment_default = demetallate_coordination_smiles(multifragment)
        assert multifragment_default["smiles"] == (
            "[O-2].[O-]c1ccccc1-c1ccccn1"
        )
        multifragment_stripped = demetallate_coordination_smiles(
            multifragment, strip_inorganic_fragments=True
        )
        assert multifragment_stripped["smiles"] == "[O-]c1ccccc1-c1ccccn1"
        self._assert_clean_demetallation_output(multifragment_stripped["smiles"])

        # If no organic fragment exists, stripping must not erase the target.
        all_inorganic = demetallate_coordination_smiles(
            "[Cl-][Ga+2]", strip_inorganic_fragments=True
        )
        assert all_inorganic["status"] == "ok"
        assert all_inorganic["smiles"] == "[Cl-]"

        # Disconnected metal salt: preserve/protonate plus explicit strip.
        salt = "O=C([O-])C.[Cl-].[Ga+3]"
        salt_preserve = demetallate_coordination_smiles(salt)
        assert salt_preserve["smiles"] == "CC(=O)[O-].[Cl-]"
        salt_protonate = demetallate_coordination_smiles(
            salt, x_donor_protonation="protonate"
        )
        assert salt_protonate["smiles"] == "CC(=O)O.[Cl-]"
        salt_stripped = demetallate_coordination_smiles(
            salt,
            x_donor_protonation="protonate",
            strip_inorganic_fragments=True,
        )
        assert salt_stripped["smiles"] == "CC(=O)O"
        self._assert_clean_demetallation_output(salt_stripped["smiles"])

    def test_batch_and_tool_forward_policy_parameters(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import (
            build_demetallation_tool,
            demetallate_batch,
        )

        direct = demetallate_batch(
            [
                {
                    "compound_id": "carb",
                    "smiles": "CC(=O)[O-]->[Ga+2]",
                },
                {
                    "compound_id": "pyr",
                    "smiles": "c1ccccn1->[Ga+3](Cl)(Cl)Cl",
                },
            ],
            x_donor_protonation="protonate",
            strip_inorganic_fragments=True,
        )
        resolved = {entry["compound_id"]: entry for entry in direct["resolved"]}
        assert direct["errors"] == []
        assert resolved["carb"]["smiles"] == "CC(=O)O"
        assert resolved["pyr"]["smiles"] == "c1ccncc1"
        assert "inorganic_fragments_stripped" in resolved["pyr"]["warnings"]

        tool = build_demetallation_tool()
        payload = json.loads(
            tool.invoke(
                {
                    "items": [
                        {
                            "compound_id": "carb",
                            "smiles": "CC(=O)[O-]->[Ga+2]",
                        }
                    ],
                    "x_donor_protonation": "protonate",
                }
            )
        )
        assert payload["errors"] == []
        assert payload["resolved"][0]["smiles"] == "CC(=O)O"

    def test_demetallation_applicability_and_provider_wiring(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.domain_tools.chemistry import (
            get_demetallation_tool_provider,
            is_demetallation_applicable,
        )

        # Prose mention of Tc alone must not trigger the tool
        assert is_demetallation_applicable(
            "The isotope Tc is used in nuclear medicine imaging."
        ) is False
        assert is_demetallation_applicable("Plain organic prose: CCO is ethanol.") is False

        # Only visual / Chemical Entities metal or DATIVE SMILES triggers
        assert is_demetallation_applicable(
            f'<visual id="Figure_2">`{self.MAG3}`</visual>'
        ) is True
        assert is_demetallation_applicable(
            f'<visual id="Figure_9">`{self.COMPLEX_9B}`</visual>'
        ) is True
        assert is_demetallation_applicable(
            "<visual id=\"Figure_1\">`CCO`</visual>"
        ) is False
        assert is_demetallation_applicable(
            "#### Chemical Entities\n| Compound | SMILES |\n| A | `[Tc+5]` |"
        ) is True

        provider = get_demetallation_tool_provider()
        assert provider.name == "demetallate_coordination_smiles"
        assert provider.auto_remind is False
        assert has_extraction_tool("demetallate_coordination_smiles") is True
        reg = ExtractionToolRegistry()
        assert reg.has("demetallate_coordination_smiles") is True
        assert reg.resolve("demetallate_coordination_smiles").name == (
            "demetallate_coordination_smiles"
        )

        project_schema = Path("config/schema.yaml")
        if project_schema.exists():
            cfg = load_schema_from_yaml(project_schema)
            assert "demetallate_coordination_smiles" not in [
                normalize_tool_spec(t).name for t in cfg.tools
            ]
            params = cfg.fields["SMILES"].validators[0].params
            assert params["demetallate_environment"] is True
            assert params["smiles_type_field"] == "SMILES_type"
            assert params["metal_field"] is None
