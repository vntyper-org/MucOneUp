"""Tests for cis-phased `--rs4072037-genotype` and configurable `--flanking-snps`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from Bio import SeqIO
from click.testing import CliRunner

from muc_one_up.cli.click_main import cli
from muc_one_up.config import load_config
from muc_one_up.read_simulator.source_tracking import ReadSourceTracker
from muc_one_up.snp_integrator import (
    RS4072037_OFFSET_BP,
    RS4072037_REF_BASE,
    build_rs4072037_snps,
    build_rs4072037_spec_entries,
    integrate_flanking_snps,
    parse_flanking_snps,
    parse_rs4072037_genotype,
    reserved_flanking_positions,
    resolve_flanking_snps,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.json"


@pytest.fixture(scope="module")
def shipped_config() -> dict[str, Any]:
    return load_config(str(CONFIG_PATH))


def _read_fasta_seqs(fa_path: Path) -> list[str]:
    return [str(rec.seq) for rec in SeqIO.parse(str(fa_path), "fasta")]


@pytest.mark.unit
class TestRs4072037AndFlankingUnit:
    """Unit tests for rs4072037 and configurable flanking SNP helpers in snp_integrator."""

    def test_ground_truth_coordinate_in_shipped_constants(
        self, shipped_config: dict[str, Any]
    ) -> None:
        for asm in ("hg38", "hg19"):
            left = shipped_config["constants"][asm]["left"]
            assert len(left) == 10000
            assert left[RS4072037_OFFSET_BP] == RS4072037_REF_BASE == "G"
            assert left[-41:-32] == "TTACGGGTT"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("G/G", ("G", "G")), ("G/A", ("G", "A")), ("A/G", ("A", "G")), ("a/a", ("A", "A"))],
    )
    def test_parse_rs4072037_genotype_valid(self, raw: str, expected: tuple[str, str]) -> None:
        assert parse_rs4072037_genotype(raw) == expected

    @pytest.mark.parametrize("bad", ["G/T", "C/C", "G", "", "A/A/G", "invalid"])
    def test_parse_rs4072037_genotype_invalid(self, bad: str) -> None:
        with pytest.raises(ValueError, match="Invalid rs4072037 genotype"):
            parse_rs4072037_genotype(bad)

    def test_parse_flanking_snps_formats_and_validation(self) -> None:
        specs = parse_flanking_snps(["1:left:-37:A,2:right:15:T", "2:left:10:c"])
        assert specs == [
            {"haplotype": 1, "side": "left", "position_offset": -37, "alt_base": "A"},
            {"haplotype": 2, "side": "right", "position_offset": 15, "alt_base": "T"},
            {"haplotype": 2, "side": "left", "position_offset": 10, "alt_base": "C"},
        ]

        for bad_spec in (
            "",
            "1:left:-37",
            "0:left:-37:A",
            "1:middle:5:A",
            "2:right:-5:T",
            "1:left:-37:X",
            "1:left:-37:A,",
        ):
            with pytest.raises(ValueError):
                parse_flanking_snps(bad_spec)

    def test_build_rs4072037_snps_and_integrate_flanking_snps(
        self, shipped_config: dict[str, Any]
    ) -> None:
        left = shipped_config["constants"]["hg38"]["left"]
        right = shipped_config["constants"]["hg38"]["right"]
        vntr = shipped_config["repeats"]["1"] + shipped_config["repeats"]["9"]
        seqs = [left + vntr + right, left + vntr + right]
        pos_37 = len(left) - 37

        assert build_rs4072037_snps("G/G", seqs, shipped_config) == []
        assert build_rs4072037_snps("G/A", seqs, shipped_config) == [
            {"haplotype": 2, "position": pos_37, "ref_base": "G", "alt_base": "A"}
        ]
        assert build_rs4072037_snps("A/A", seqs, shipped_config) == [
            {"haplotype": 1, "position": pos_37, "ref_base": "G", "alt_base": "A"},
            {"haplotype": 2, "position": pos_37, "ref_base": "G", "alt_base": "A"},
        ]

        mod_seqs, applied = integrate_flanking_snps(
            seqs,
            shipped_config,
            rs4072037_genotype="G/A",
            flanking_snps=["2:right:15:T"],
        )
        assert mod_seqs[0][pos_37] == "G"
        assert mod_seqs[1][pos_37] == "A"
        right_start = len(left) + len(vntr)
        assert mod_seqs[1][right_start + 15] == "T"
        assert len(applied[0]) == 0
        assert len(applied[1]) == 2

    def test_resolve_flanking_snps_rejects_conflicts_and_oob(
        self, shipped_config: dict[str, Any]
    ) -> None:
        left = shipped_config["constants"]["hg38"]["left"]
        right = shipped_config["constants"]["hg38"]["right"]
        vntr = shipped_config["repeats"]["1"] + shipped_config["repeats"]["9"]
        seqs = [left + vntr + right, left + vntr + right]

        with pytest.raises(ValueError, match="Conflicting flanking SNPs"):
            integrate_flanking_snps(
                seqs,
                shipped_config,
                rs4072037_genotype="A/A",
                flanking_snps=["1:left:-37:T"],
            )

        # Reference-matching entries must also participate in conflict detection
        with pytest.raises(ValueError, match="Conflicting flanking SNPs"):
            integrate_flanking_snps(
                seqs,
                shipped_config,
                rs4072037_genotype="G/A",
                flanking_snps=["1:left:-37:T"],
            )
        with pytest.raises(ValueError, match="Conflicting flanking SNPs"):
            integrate_flanking_snps(
                seqs,
                shipped_config,
                flanking_snps=["1:left:-37:G,1:left:-37:T"],
            )
        with pytest.raises(ValueError, match="Conflicting flanking SNPs"):
            integrate_flanking_snps(
                seqs,
                shipped_config,
                flanking_snps=["1:left:-37:T,1:left:-37:G"],
            )

        # Identical reference-matching specs deduplicate without error
        mod_dedup, applied_dedup = integrate_flanking_snps(
            seqs,
            shipped_config,
            rs4072037_genotype="G/A",
            flanking_snps=["1:left:-37:G"],
        )
        assert mod_dedup[0][len(left) - 37] == "G"
        assert mod_dedup[1][len(left) - 37] == "A"
        assert len(applied_dedup[0]) == 0
        assert len(applied_dedup[1]) == 1

        with pytest.raises(ValueError, match="out of bounds"):
            resolve_flanking_snps(
                parse_flanking_snps("1:left:-20000:A"),
                seqs,
                shipped_config,
            )

        with pytest.raises(ValueError, match="out of range"):
            resolve_flanking_snps(
                parse_flanking_snps("3:left:-37:A"),
                seqs,
                shipped_config,
            )

        # Short sequences without vntr_boundaries must raise ValueError, never IndexError
        with pytest.raises(ValueError, match="shorter than left flank length"):
            resolve_flanking_snps(
                parse_flanking_snps("1:left:-37:A"),
                ["ACGT", "ACGT"],
                shipped_config,
            )
        with pytest.raises(ValueError, match="shorter than left flank length"):
            resolve_flanking_snps(
                parse_flanking_snps("1:right:0:A"),
                ["ACGT", "ACGT"],
                shipped_config,
            )
        with pytest.raises(ValueError, match="right flank is absent"):
            resolve_flanking_snps(
                parse_flanking_snps("1:right:0:A"),
                [left + vntr, left + vntr],
                shipped_config,
            )
        with pytest.raises(ValueError, match="out of bounds"):
            resolve_flanking_snps(
                parse_flanking_snps("1:left:-37:A"),
                ["ACGT", "ACGT"],
                shipped_config,
                vntr_boundaries=[{"start": 100, "end": 200}, {"start": 100, "end": 200}],
            )


@pytest.mark.unit
@pytest.mark.cli
class TestFlankingSNPsCLI:
    """CLI end-to-end tests for --rs4072037-genotype and --flanking-snps."""

    @pytest.mark.parametrize(
        ("genotype", "exp_hap1", "exp_hap2", "exp_counts"),
        [
            ("G/G", "G", "G", [0, 0]),
            ("G/A", "G", "A", [0, 1]),
            ("A/G", "A", "G", [1, 0]),
            ("A/A", "A", "A", [1, 1]),
        ],
    )
    def test_cli_rs4072037_genotype_cis_phased_across_haplotypes(
        self,
        shipped_config: dict[str, Any],
        tmp_path: Path,
        genotype: str,
        exp_hap1: str,
        exp_hap2: str,
        exp_counts: list[int],
    ) -> None:
        runner = CliRunner()
        out_dir = tmp_path / genotype.replace("/", "_")
        res = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(out_dir),
                "--out-base",
                "rs",
                "--fixed-lengths",
                "30",
                "--rs4072037-genotype",
                genotype,
                "--track-read-source",
                "--seed",
                "42",
            ],
        )
        assert res.exit_code == 0, res.output

        left_len = len(shipped_config["constants"]["hg38"]["left"])
        pos_37 = left_len - 37
        seqs = _read_fasta_seqs(out_dir / "rs.001.simulated.fa")
        assert len(seqs) == 2

        hap1_left = seqs[0][:left_len]
        hap2_left = seqs[1][:left_len]
        assert hap1_left[-37] == exp_hap1
        assert hap2_left[-37] == exp_hap2
        assert seqs[0][pos_37] == exp_hap1
        assert seqs[1][pos_37] == exp_hap2

        stats = json.loads((out_dir / "rs.001.simulation_stats.json").read_text(encoding="utf-8"))
        assert [hs["snp_count"] for hs in stats["haplotype_statistics"]] == exp_counts
        if sum(exp_counts) > 0:
            tracker = ReadSourceTracker.from_companion_files(
                str(out_dir / "rs.001.simulation_stats.json")
            )
            assert tracker is not None
            if exp_hap2 == "A":
                assert [s.position for s in tracker.coordinate_maps[2].snp_positions] == [pos_37]

    def test_cli_flanking_snps_repeatable_comma_and_mutation_shift_consistency(
        self, shipped_config: dict[str, Any], tmp_path: Path
    ) -> None:
        runner = CliRunner()
        left_len = len(shipped_config["constants"]["hg38"]["left"])
        right_len = len(shipped_config["constants"]["hg38"]["right"])

        # Dual mutation mode (normal,dupC on hap 1) + rs4072037 G/A + right flank SNP on hap 1
        dual_dir = tmp_path / "dual_flank"
        res = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(dual_dir),
                "--out-base",
                "dual",
                "--fixed-lengths",
                "40",
                "--mutation-name",
                "normal,dupC",
                "--mutation-targets",
                "1,20",
                "--rs4072037-genotype",
                "G/A",
                "--flanking-snps",
                "1:right:15:T",
                "--seed",
                "42",
            ],
        )
        assert res.exit_code == 0, res.output

        norm_seqs = _read_fasta_seqs(dual_dir / "dual.001.normal.simulated.fa")
        mut_seqs = _read_fasta_seqs(dual_dir / "dual.001.mut.simulated.fa")
        assert len(mut_seqs[0]) == len(norm_seqs[0]) + 1

        # Verify left[-37] on hap1/hap2 and right[15] on hap1 in BOTH normal and mutated FASTAs
        assert norm_seqs[0][:left_len][-37] == "G"
        assert norm_seqs[1][:left_len][-37] == "A"
        assert mut_seqs[0][:left_len][-37] == "G"
        assert mut_seqs[1][:left_len][-37] == "A"

        norm_hap1_right = norm_seqs[0][-right_len:]
        mut_hap1_right = mut_seqs[0][-right_len:]
        assert norm_hap1_right[15] == "T"
        assert mut_hap1_right[15] == "T"

        norm_stats = json.loads(
            (dual_dir / "dual.001.normal.simulation_stats.json").read_text(encoding="utf-8")
        )
        mut_stats = json.loads(
            (dual_dir / "dual.001.mut.simulation_stats.json").read_text(encoding="utf-8")
        )
        norm_r15_pos = norm_stats["haplotype_statistics"][0]["applied_snps"][0]["position"]
        mut_r15_pos = mut_stats["haplotype_statistics"][0]["applied_snps"][0]["position"]
        assert mut_r15_pos == norm_r15_pos + 1
        assert norm_seqs[0][norm_r15_pos] == "T"
        assert mut_seqs[0][mut_r15_pos] == "T"

        # Comma-separated --flanking-snps matches repeatable --flanking-snps
        comma_dir = tmp_path / "comma_flank"
        rep_dir = tmp_path / "rep_flank"
        res_comma = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(comma_dir),
                "--out-base",
                "c",
                "--fixed-lengths",
                "30",
                "--flanking-snps",
                "1:left:-37:A,2:right:15:T",
                "--seed",
                "42",
            ],
        )
        res_rep = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(rep_dir),
                "--out-base",
                "c",
                "--fixed-lengths",
                "30",
                "--flanking-snps",
                "1:left:-37:A",
                "--flanking-snps",
                "2:right:15:T",
                "--seed",
                "42",
            ],
        )
        assert res_comma.exit_code == 0, res_comma.output
        assert res_rep.exit_code == 0, res_rep.output
        assert (comma_dir / "c.001.simulated.fa").read_bytes() == (
            rep_dir / "c.001.simulated.fa"
        ).read_bytes()

    def test_cli_single_mutation_and_random_snps_with_rs4072037(
        self, shipped_config: dict[str, Any], tmp_path: Path
    ) -> None:
        runner = CliRunner()
        out_dir = tmp_path / "single_rand"
        snp_out = tmp_path / "rand_snps.tsv"
        res = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(out_dir),
                "--out-base",
                "sr",
                "--fixed-lengths",
                "35",
                "--mutation-name",
                "insG_pos54",
                "--rs4072037-genotype",
                "G/A",
                "--flanking-snps",
                "1:right:15:T",
                "--random-snps",
                "--random-snp-density",
                "0.5",
                "--random-snp-output-file",
                str(snp_out),
                "--seed",
                "42",
            ],
        )
        assert res.exit_code == 0, res.output

        left_len = len(shipped_config["constants"]["hg38"]["left"])
        right_len = len(shipped_config["constants"]["hg38"]["right"])
        seqs = _read_fasta_seqs(out_dir / "sr.001.simulated.fa")
        assert seqs[1][:left_len][-37] == "A"
        assert seqs[0][-right_len:][15] == "T"

        stats = json.loads((out_dir / "sr.001.simulation_stats.json").read_text(encoding="utf-8"))
        assert stats["muc1_fs_summary"]["produces_muc1_fs"] is True
        hap1_positions = {s["position"] for s in stats["haplotype_statistics"][0]["applied_snps"]}
        hap2_positions = {s["position"] for s in stats["haplotype_statistics"][1]["applied_snps"]}
        assert (len(seqs[0]) - right_len + 15) in hap1_positions
        assert (left_len - 37) in hap2_positions

    def test_cli_rejects_invalid_rs4072037_and_haploid(self, tmp_path: Path) -> None:
        runner = CliRunner()
        res_bad = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(tmp_path / "bad"),
                "--rs4072037-genotype",
                "G/T",
            ],
        )
        assert res_bad.exit_code != 0

        res_haploid = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(tmp_path / "hap1"),
                "--num-haplotypes",
                "1",
                "--rs4072037-genotype",
                "G/A",
            ],
        )
        assert res_haploid.exit_code != 0

        res_conflict = runner.invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(tmp_path / "conflict"),
                "--fixed-lengths",
                "30",
                "--rs4072037-genotype",
                "G/A",
                "--flanking-snps",
                "1:left:-37:T",
            ],
        )
        assert res_conflict.exit_code != 0
        assert "Conflicting flanking SNPs" in res_conflict.output

    def test_rs4072037_spec_entries_and_gg_reserves_random_snps(
        self, shipped_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        specs = build_rs4072037_spec_entries("G/A", 2)
        assert len(specs) == 2
        assert specs[0]["haplotype"] == 1 and specs[0]["alt_base"] == "G"
        assert specs[1]["haplotype"] == 2 and specs[1]["alt_base"] == "A"
        with pytest.raises(ValueError, match="requires at least 2 haplotypes"):
            build_rs4072037_spec_entries("G/G", 1)

        left = shipped_config["constants"]["hg38"]["left"]
        right = shipped_config["constants"]["hg38"]["right"]
        vntr = shipped_config["repeats"]["1"] + shipped_config["repeats"]["9"]
        seqs = [left + vntr + right, left + vntr + right]
        pos_37 = len(left) - 37
        assert reserved_flanking_positions(
            build_rs4072037_spec_entries("G/G", 2), seqs, shipped_config
        ) == {(1, pos_37), (2, pos_37)}

        # Force generate_random_snps to propose mutations right on left[-37] for both haplotypes
        # plus one unrelated flank SNP; G/G must reserve -37 on both haplotypes and keep G!
        def fake_random_snps(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return [
                {"haplotype": 1, "position": pos_37, "ref_base": "G", "alt_base": "A"},
                {"haplotype": 2, "position": pos_37, "ref_base": "G", "alt_base": "T"},
                {"haplotype": 1, "position": 10, "ref_base": left[10], "alt_base": "T"},
            ]

        monkeypatch.setattr("muc_one_up.cli.snps.generate_random_snps", fake_random_snps)

        out_dir = tmp_path / "gg_reserved"
        snp_out = tmp_path / "gg_rand.tsv"
        res = CliRunner().invoke(
            cli,
            [
                "--config",
                str(CONFIG_PATH),
                "simulate",
                "--out-dir",
                str(out_dir),
                "--out-base",
                "gg",
                "--fixed-lengths",
                "30",
                "--rs4072037-genotype",
                "G/G",
                "--random-snps",
                "--random-snp-density",
                "1.0",
                "--random-snp-output-file",
                str(snp_out),
                "--seed",
                "42",
            ],
        )
        assert res.exit_code == 0, res.output

        out_seqs = _read_fasta_seqs(out_dir / "gg.001.simulated.fa")
        assert out_seqs[0][pos_37] == "G"
        assert out_seqs[1][pos_37] == "G"
        assert out_seqs[0][10] == "T"

        written_snps = [
            line
            for line in snp_out.read_text(encoding="utf-8").splitlines()
            if not line.startswith("#")
        ]
        assert len(written_snps) == 1
        assert written_snps[0].startswith("1\t10\t")

        stats = json.loads((out_dir / "gg.001.simulation_stats.json").read_text(encoding="utf-8"))
        assert stats["haplotype_statistics"][0]["snp_count"] == 1
        assert stats["haplotype_statistics"][1]["snp_count"] == 0

    def test_reads_amplicon_empirical_pacbio_profile_without_pbsim3_model(
        self, tmp_path: Path
    ) -> None:
        """Empirical PacBio profiles like hifi_revio_amplicon_v2 do not need model_type/model_file."""
        partial_cfg = {
            "tools": {"samtools": "samtools", "minimap2": "minimap2"},
            "amplicon_params": {
                "forward_primer": "GGAGAAAAGGAGACTTCGGCTACCCAG",
                "reverse_primer": "GCCGTTGTGCACCAGAGTAGAAGCTGA",
            },
        }
        cfg_path = tmp_path / "partial_pacbio.json"
        cfg_path.write_text(json.dumps(partial_cfg), encoding="utf-8")
        fasta_path = tmp_path / "haps.fa"
        fasta_path.write_text(">hap1\nACGT\n", encoding="utf-8")

        captured: dict[str, Any] = {}

        def fake_batch(cfg: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            captured["config"] = cfg

        runner = CliRunner()
        with patch("muc_one_up.cli.commands.reads._run_batch_simulation", side_effect=fake_batch):
            ok_res = runner.invoke(
                cli,
                [
                    "--config",
                    str(cfg_path),
                    "reads",
                    "amplicon",
                    str(fasta_path),
                    "--read-profile",
                    "hifi_revio_amplicon_v2",
                    "--coverage",
                    "50",
                    "--no-align",
                    "--out-dir",
                    str(tmp_path / "out_ok"),
                ],
            )
            assert ok_res.exit_code == 0, ok_res.output
            assert captured["config"]["read_model"]["name"] == "hifi_revio_amplicon_v2"
            assert captured["config"]["pacbio_params"]["coverage"] == 50

            # Non-empirical PacBio profile (hifi_amplicon_v1) still requires model_type/model_file
            non_emp_res = runner.invoke(
                cli,
                [
                    "--config",
                    str(cfg_path),
                    "reads",
                    "amplicon",
                    str(fasta_path),
                    "--read-profile",
                    "hifi_amplicon_v1",
                    "--out-dir",
                    str(tmp_path / "out_v1"),
                ],
            )
            assert non_emp_res.exit_code != 0
            assert "Missing required PacBio parameters" in non_emp_res.output

            # WGS reads pacbio always requires model_type/model_file
            wgs_cfg = {**partial_cfg, "read_model": {"profile": "hifi_revio_amplicon_v2"}}
            wgs_cfg_path = tmp_path / "wgs_pacbio.json"
            wgs_cfg_path.write_text(json.dumps(wgs_cfg), encoding="utf-8")
            wgs_res = runner.invoke(
                cli,
                [
                    "--config",
                    str(wgs_cfg_path),
                    "reads",
                    "pacbio",
                    str(fasta_path),
                    "--out-dir",
                    str(tmp_path / "out_wgs"),
                ],
            )
            assert wgs_res.exit_code != 0
            assert "Missing required PacBio parameters" in wgs_res.output
