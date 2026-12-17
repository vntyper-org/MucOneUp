"""Tests for Wave-1 mutation catalog fixes (`insG_pos54`/`insA_pos54`) and `probabilities_extended`."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from jsonschema import ValidationError

from muc_one_up.analysis.frameshift import analyze_exon2_frameshift
from muc_one_up.cli.click_main import cli
from muc_one_up.cli.mutations import (
    apply_mutation_pipeline,
    find_random_mutation_target,
    resolve_sweep_mutation_positions,
)
from muc_one_up.cli.options import SimulationOptions
from muc_one_up.config import (
    load_config,
    resolve_probabilities,
    validate_simulation_config,
    with_extended_probabilities,
)
from muc_one_up.exceptions import ConfigurationError, MutationError
from muc_one_up.mutate import (
    CONSERVED_ANCHOR_REPEATS,
    apply_mutations,
    select_interior_conversion_positions,
)
from muc_one_up.simulate import simulate_diploid
from muc_one_up.type_defs import HaplotypeResult, MutationTarget, RepeatUnit

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.json"


@pytest.fixture(scope="module")
def shipped_config() -> dict[str, Any]:
    return load_config(str(CONFIG_PATH))


@pytest.mark.unit
class TestRareMotifPermissiveConversion:
    """Verify insG_pos54 (bJ) and insA_pos54 (aH) never crash on random chains."""

    @pytest.mark.parametrize("mut_name", ["insG_pos54", "insA_pos54"])
    @pytest.mark.parametrize("seed", [1, 2, 3, 7, 13, 42, 99, 123])
    def test_random_chains_never_crash_and_preserve_chain_length(
        self, shipped_config: dict[str, Any], mut_name: str, seed: int
    ) -> None:
        rng = random.Random(seed)
        results = simulate_diploid(shipped_config, num_haplotypes=2, rng=rng)
        target_repeat = shipped_config["mutations"][mut_name]["allowed_repeats"][0]

        # Canonical chains almost never contain aH/bJ; fallback must select interior unit
        targets = find_random_mutation_target(results, shipped_config, mut_name, rng=rng)
        assert len(targets) == 1
        target = targets[0]
        target_chain = results[target.haplotype_index - 1].chain
        assert 2 <= target.repeat_index <= len(target_chain) - 1
        assert target_chain[target.repeat_index - 1].symbol not in CONSERVED_ANCHOR_REPEATS

        updated, mutated_units = apply_mutations(
            config=shipped_config,
            results=results,
            mutation_name=mut_name,
            targets=targets,
            rng=rng,
        )

        orig_hr = results[target.haplotype_index - 1]
        mut_hr = updated[target.haplotype_index - 1]
        assert len(mut_hr.chain) == len(orig_hr.chain)
        assert mut_hr.chain[target.repeat_index - 1] == RepeatUnit(target_repeat, mutated=True)
        assert len(mut_hr.sequence) == len(orig_hr.sequence) + 1

        # Verify exact HGVS pos54 insertion in the converted unit
        base_unit = shipped_config["repeats"][target_repeat]
        inserted_base = "G" if mut_name == "insG_pos54" else "A"
        assert mutated_units[target.haplotype_index] == [
            (target.repeat_index, base_unit[:54] + inserted_base + base_unit[54:])
        ]

        # Verify Exon-2 frameshift produces canonical MUC1-fs
        left = shipped_config["constants"]["hg38"]["left"]
        right = shipped_config["constants"]["hg38"]["right"]
        vntr = mut_hr.sequence[len(left) : len(mut_hr.sequence) - len(right)]
        fs = analyze_exon2_frameshift(
            vntr,
            right,
            repeat_chain=mut_hr.chain,
            repeat_lengths=mut_hr._repeat_lengths,
            repeats_dict=shipped_config["repeats"],
        )
        assert fs.produces_muc1_fs is True
        assert fs.frameshift_repeat_index == target.repeat_index
        assert fs.ptc_offset_post_vntr_bp == 92

    @pytest.mark.parametrize("mut_name", ["insG_pos54", "insA_pos54"])
    def test_random_target_is_deterministic_from_seed(
        self, shipped_config: dict[str, Any], mut_name: str
    ) -> None:
        r1 = simulate_diploid(shipped_config, num_haplotypes=2, fixed_lengths=[50, 60], seed=42)
        r2 = simulate_diploid(shipped_config, num_haplotypes=2, fixed_lengths=[50, 60], seed=42)

        t1 = find_random_mutation_target(r1, shipped_config, mut_name, rng=random.Random(42))
        t2 = find_random_mutation_target(r2, shipped_config, mut_name, rng=random.Random(42))
        assert t1 == t2

        u1, mu1 = apply_mutations(shipped_config, r1, mut_name, t1, rng=random.Random(42))
        u2, mu2 = apply_mutations(shipped_config, r2, mut_name, t2, rng=random.Random(42))
        assert u1[0].sequence == u2[0].sequence
        assert u1[1].sequence == u2[1].sequence
        assert mu1 == mu2

    @pytest.mark.parametrize("mut_name", ["insG_pos54", "insA_pos54"])
    @pytest.mark.parametrize("seed", [1, 5, 19, 42, 77])
    def test_resolve_sweep_positions_auto_never_crashes_on_random_chains(
        self, shipped_config: dict[str, Any], mut_name: str, seed: int
    ) -> None:
        results = simulate_diploid(
            shipped_config, num_haplotypes=2, fixed_lengths=[80, 50], seed=seed
        )
        targets = resolve_sweep_mutation_positions("auto", results, shipped_config, mut_name)
        assert len(targets) >= 5

        hap1_chain = results[0].chain
        for target in targets:
            assert target.haplotype_index == 1
            assert 2 <= target.repeat_index <= len(hap1_chain) - 1
            assert hap1_chain[target.repeat_index - 1].symbol not in CONSERVED_ANCHOR_REPEATS

            updated, _ = apply_mutations(shipped_config, results, mut_name, [target])
            assert len(updated[0].chain) == len(hap1_chain)
            assert updated[0].chain[target.repeat_index - 1].mutated is True

        # Also test auto:3 on haplotype 2
        hap2_targets = resolve_sweep_mutation_positions(
            "2:auto:3", results, shipped_config, mut_name
        )
        assert len(hap2_targets) == 3
        assert all(t.haplotype_index == 2 for t in hap2_targets)

    def test_strict_mode_rejects_conversion_for_target_selection_and_sweep(
        self, shipped_config: dict[str, Any]
    ) -> None:
        strict_cfg = copy.deepcopy(shipped_config)
        strict_cfg["mutations"]["insG_pos54"]["strict_mode"] = True

        # Build chain guaranteed to lack 'bJ'
        repeats = strict_cfg["repeats"]
        left = strict_cfg["constants"]["hg38"]["left"]
        right = strict_cfg["constants"]["hg38"]["right"]
        syms = ["1", "2", "3", "4", "5", "X", "X", "A", "X", "6", "7", "8", "9"]
        results = [
            HaplotypeResult(
                sequence=left + "".join(repeats[s] for s in syms) + right,
                chain=[RepeatUnit(s) for s in syms],
            )
        ]

        with pytest.raises(MutationError, match="strict_mode=True"):
            find_random_mutation_target(results, strict_cfg, "insG_pos54")

        with pytest.raises(MutationError, match="strict_mode=True"):
            resolve_sweep_mutation_positions("auto", results, strict_cfg, "insG_pos54")

        with pytest.raises(ValueError, match="strict_mode=false"):
            apply_mutations(strict_cfg, results, "insG_pos54", [MutationTarget(1, 6)])

        # Pipeline wraps ValueError into MutationError
        opts = SimulationOptions(
            config="c.json", out_base="b", out_dir=".", mutation_targets=["1,6"]
        )
        with pytest.raises(MutationError, match="Mutation application failed"):
            apply_mutation_pipeline(opts, strict_cfg, results, "insG_pos54", False, None)

        # When 'bJ' IS present in chain, strict_mode=True succeeds cleanly
        syms_with_bj = ["1", "2", "3", "4", "5", "X", "bJ", "X", "6", "7", "8", "9"]
        results_bj = [
            HaplotypeResult(
                sequence=left + "".join(repeats[s] for s in syms_with_bj) + right,
                chain=[RepeatUnit(s) for s in syms_with_bj],
            )
        ]
        assert find_random_mutation_target(results_bj, strict_cfg, "insG_pos54") == [
            MutationTarget(1, 7)
        ]
        assert resolve_sweep_mutation_positions("auto", results_bj, strict_cfg, "insG_pos54") == [
            MutationTarget(1, 7)
        ]

    def test_select_interior_conversion_positions_skips_anchors_and_short_chains(self) -> None:
        assert select_interior_conversion_positions([RepeatUnit("1"), RepeatUnit("9")]) == []
        only_anchors = [
            RepeatUnit(s) for s in ("1", "2", "3", "4p", "5", "5C", "6", "6p", "7", "8", "9")
        ]
        assert select_interior_conversion_positions(only_anchors) == []
        mixed = [RepeatUnit(s) for s in ("1", "2", "X", "A", "6", "9")]
        assert select_interior_conversion_positions(mixed) == [3, 4]


@pytest.mark.unit
@pytest.mark.cli
class TestRareMotifCLIAndSweep:
    """End-to-end CLI tests for insG_pos54 / insA_pos54 random targets, explicit targets, and sweeps."""

    @pytest.mark.parametrize("mut_name", ["insG_pos54", "insA_pos54"])
    def test_cli_simulate_random_and_explicit_target_and_sweep(
        self, tmp_path: Path, mut_name: str
    ) -> None:
        runner = CliRunner()

        # 1. Random target on random chain
        rand_dir = tmp_path / f"{mut_name}_rand"
        res_rand = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(rand_dir),
                "--out-base",
                "rand",
                "--mutation-name",
                mut_name,
                "--output-structure",
                "--seed",
                "42",
            ],
        )
        assert res_rand.exit_code == 0, res_rand.output
        stats = json.loads((rand_dir / "rand.001.simulation_stats.json").read_text())
        assert stats["muc1_fs_summary"]["produces_muc1_fs"] is True
        assert stats["muc1_fs_summary"]["ptc_offset_post_vntr_bp"] == 92

        # 2. Explicit --mutation-targets
        exp_dir = tmp_path / f"{mut_name}_explicit"
        res_exp = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(exp_dir),
                "--out-base",
                "exp",
                "--fixed-lengths",
                "40",
                "--mutation-name",
                mut_name,
                "--mutation-targets",
                "1,15",
                "--seed",
                "42",
            ],
        )
        assert res_exp.exit_code == 0, res_exp.output
        exp_stats = json.loads((exp_dir / "exp.001.simulation_stats.json").read_text())
        assert exp_stats["muc1_fs_summary"]["frameshift_repeat_index"] == 15
        assert exp_stats["muc1_fs_summary"]["produces_muc1_fs"] is True

        # 3. Auto sweep
        sweep_dir = tmp_path / f"{mut_name}_sweep"
        res_sweep = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(sweep_dir),
                "--out-base",
                "sw",
                "--fixed-lengths",
                "80",
                "--fixed-lengths",
                "50",
                "--mutation-name",
                mut_name,
                "--sweep-mutation-positions",
                "auto",
                "--seed",
                "42",
            ],
        )
        assert res_sweep.exit_code == 0, res_sweep.output
        summary = json.loads((sweep_dir / "sw.sweep_summary.json").read_text())
        assert len(summary["positions"]) >= 5
        aa_lengths = [p["muc1_fs_vntr_aa"] for p in summary["positions"]]
        assert aa_lengths == sorted(aa_lengths, reverse=True)
        assert all(p["produces_muc1_fs"] is True for p in summary["positions"])


@pytest.mark.unit
class TestProbabilitiesExtended:
    """Tests for probabilities_extended schema, opt-in behavior, and historical invariance."""

    def test_shipped_probabilities_extended_schema_and_rare_repeats(
        self, shipped_config: dict[str, Any]
    ) -> None:
        validate_simulation_config(shipped_config)
        ext = shipped_config["probabilities_extended"]
        repeats = set(shipped_config["repeats"].keys())

        assert "aH" in ext and "bJ" in ext
        incoming_ah = [src for src, targets in ext.items() if targets.get("aH", 0) > 0]
        incoming_bj = [src for src, targets in ext.items() if targets.get("bJ", 0) > 0]
        assert incoming_ah
        assert incoming_bj

        for src, row in ext.items():
            assert src in repeats
            assert abs(sum(row.values()) - 1.0) < 1e-12
            for target, prob in row.items():
                assert target in repeats or target == "END"
                assert prob > 0

    def test_schema_rejects_invalid_probabilities_extended(
        self, shipped_config: dict[str, Any]
    ) -> None:
        bad_zero = copy.deepcopy(shipped_config)
        bad_zero["probabilities_extended"]["X"]["aH"] = 0.0
        with pytest.raises(ConfigurationError, match="probabilities_extended"):
            validate_simulation_config(bad_zero)

        bad_target = copy.deepcopy(shipped_config)
        bad_target["probabilities_extended"]["X"]["NONEXISTENT"] = 0.01
        with pytest.raises(ConfigurationError, match="probabilities_extended"):
            validate_simulation_config(bad_target)

        missing_ext = copy.deepcopy(shipped_config)
        del missing_ext["probabilities_extended"]
        missing_ext["use_extended_probabilities"] = True
        with pytest.raises(ConfigurationError, match="probabilities_extended"):
            validate_simulation_config(missing_ext)

    def test_default_seeded_output_is_byte_identical_to_canonical_without_extended(
        self, shipped_config: dict[str, Any], tmp_path: Path
    ) -> None:
        canonical_only = copy.deepcopy(shipped_config)
        canonical_only.pop("probabilities_extended", None)
        canonical_path = tmp_path / "canonical_only.json"
        canonical_path.write_text(json.dumps(canonical_only), encoding="utf-8")

        for seed in (7, 42, 99):
            res_default = simulate_diploid(shipped_config, num_haplotypes=2, seed=seed)
            res_canon = simulate_diploid(canonical_only, num_haplotypes=2, seed=seed)
            assert [r.as_tuple() for r in res_default] == [r.as_tuple() for r in res_canon]

        # Also check CLI FASTA byte-identity
        runner = CliRunner()
        out_shipped = tmp_path / "shipped_cli"
        out_canon = tmp_path / "canon_cli"
        r1 = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(out_shipped),
                "--out-base",
                "sim",
                "--seed",
                "42",
            ],
        )
        r2 = runner.invoke(
            cli,
            [
                "--config",
                str(canonical_path),
                "simulate",
                "--out-dir",
                str(out_canon),
                "--out-base",
                "sim",
                "--seed",
                "42",
            ],
        )
        assert r1.exit_code == 0, r1.output
        assert r2.exit_code == 0, r2.output
        fa1 = (out_shipped / "sim.001.simulated.fa").read_bytes()
        fa2 = (out_canon / "sim.001.simulated.fa").read_bytes()
        assert hashlib.sha256(fa1).hexdigest() == hashlib.sha256(fa2).hexdigest()

    def test_opt_in_probabilities_extended_samples_aH_and_bJ_across_api_and_cli(
        self, shipped_config: dict[str, Any], tmp_path: Path
    ) -> None:
        # API helpers
        assert resolve_probabilities(shipped_config) == shipped_config["probabilities"]
        assert (
            resolve_probabilities(shipped_config, extended=True)
            == shipped_config["probabilities_extended"]
        )
        ext_cfg = with_extended_probabilities(shipped_config)

        # Simulate batch of haplotypes and verify both aH and bJ occur naturally
        haplotypes = simulate_diploid(
            ext_cfg, num_haplotypes=80, fixed_lengths=[60] * 80, seed=2025
        )
        all_syms = {ru.symbol for hr in haplotypes for ru in hr.chain}
        assert "aH" in all_syms
        assert "bJ" in all_syms

        # Config flag load_config("use_extended_probabilities": true)
        flagged_cfg = copy.deepcopy(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        flagged_cfg["use_extended_probabilities"] = True
        flagged_path = tmp_path / "flagged.json"
        flagged_path.write_text(json.dumps(flagged_cfg), encoding="utf-8")
        loaded_flagged = load_config(str(flagged_path))
        assert loaded_flagged["probabilities"] == loaded_flagged["probabilities_extended"]

        # Invalid ValidationError via load_config when use_extended_probabilities=true & missing table
        bad_flagged = copy.deepcopy(flagged_cfg)
        del bad_flagged["probabilities_extended"]
        bad_path = tmp_path / "bad_flagged.json"
        bad_path.write_text(json.dumps(bad_flagged), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_config(str(bad_path))

        # CLI --extended-probabilities
        cli_dir = tmp_path / "cli_ext"
        res = CliRunner().invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--extended-probabilities",
                "--num-haplotypes",
                "40",
                "--fixed-lengths",
                "60",
                "--out-dir",
                str(cli_dir),
                "--out-base",
                "ext",
                "--output-structure",
                "--seed",
                "2025",
            ],
        )
        assert res.exit_code == 0, res.output
        struct_txt = (cli_dir / "ext.001.vntr_structure.txt").read_text(encoding="utf-8")
        assert "aH" in struct_txt and "bJ" in struct_txt
