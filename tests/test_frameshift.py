"""Tests for exact Exon-2 MUC1-fs frameshift analysis, late-VNTR toxic detection, and position sweeps."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from click.testing import CliRunner

from muc_one_up.analysis.frameshift import (
    EXON1_EXON2_5P_AA_SHORT,
    EXON2_3P_LEN_BP,
    MUC1FS_PTC_OFFSET_BP,
    MUC1FS_TAIL_AA,
    analyze_exon2_frameshift,
    summarize_diploid_frameshift,
)
from muc_one_up.cli.analysis import run_orf_analysis_standalone
from muc_one_up.cli.click_main import cli
from muc_one_up.mutate import apply_mutations
from muc_one_up.simulate import simulate_diploid
from muc_one_up.simulation_statistics import generate_simulation_statistics
from muc_one_up.toxic_protein_detector import detect_toxic_protein_in_sequence
from muc_one_up.type_defs import HaplotypeResult, MutationTarget, RepeatUnit

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


@pytest.fixture(scope="module")
def full_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _build_uniform_x_haplotype(
    cfg: dict, n_repeats: int = 60, mut_pos: int | None = None, mut_name: str | None = None
) -> HaplotypeResult:
    """Build deterministic 1-2-3-4-5-X...-6-7-8-9 haplotype of length n_repeats."""
    repeats = cfg["repeats"]
    left = cfg["constants"]["hg38"]["left"]
    right = cfg["constants"]["hg38"]["right"]
    symbols = ["1", "2", "3", "4", "5"] + ["X"] * (n_repeats - 9) + ["6", "7", "8", "9"]
    vntr = "".join(repeats[s] for s in symbols)
    hr = HaplotypeResult(sequence=left + vntr + right, chain=[RepeatUnit(s) for s in symbols])
    if mut_pos is not None and mut_name is not None:
        mutated, _ = apply_mutations(
            config=cfg,
            results=[hr],
            mutation_name=mut_name,
            targets=[MutationTarget(1, mut_pos)],
        )
        return mutated[0]
    return hr


def test_exon2_frameshift_three_regimes_and_exact_ptc(full_config: dict) -> None:
    """Verify in_frame (WT + benign), +1_mod3 (dupC), and +2_mod3 (-1 bp del) regimes."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    # 1. WT (60 repeats, in_frame)
    wt = _build_uniform_x_haplotype(full_config, n_repeats=60)
    wt_vntr = wt.sequence[len(left) : len(wt.sequence) - len(right)]
    wt_res = analyze_exon2_frameshift(
        wt_vntr,
        right,
        repeat_chain=wt.chain,
        repeat_lengths=[60] * 60,
        repeats_dict=full_config["repeats"],
    )
    assert wt_res.reading_frame_shift == "in_frame"
    assert wt_res.produces_muc1_fs is False
    assert wt_res.ptc_in_exon2 is False
    assert wt_res.ptc_offset_post_vntr_bp is None
    assert wt_res.frameshift_repeat_index is None
    assert wt_res.downstream_frameshifted_repeats == 0
    assert wt_res.muc1_fs_vntr_aa == 0
    assert wt_res.muc1_fs_translated_aa == 0
    assert wt_res.total_vntr_aa == 1200
    assert wt_res.exploratory_research_use_only is True

    # 2. Benign in-frame (+3 bp insCCC_benign @ r20)
    benign = _build_uniform_x_haplotype(
        full_config, n_repeats=60, mut_pos=20, mut_name="insCCC_benign"
    )
    benign_vntr = benign.sequence[len(left) : len(benign.sequence) - len(right)]
    benign_lens = [60] * 19 + [63] + [60] * 40
    benign_res = analyze_exon2_frameshift(
        benign_vntr,
        right,
        repeat_chain=benign.chain,
        repeat_lengths=benign_lens,
        repeats_dict=full_config["repeats"],
    )
    assert benign_res.reading_frame_shift == "in_frame"
    assert benign_res.produces_muc1_fs is False
    assert benign_res.ptc_in_exon2 is False

    # 3. Canonical +1_mod3 MUC1-fs (dupC @ r20 on 60u)
    dupc20 = _build_uniform_x_haplotype(full_config, n_repeats=60, mut_pos=20, mut_name="dupC")
    dupc20_vntr = dupc20.sequence[len(left) : len(dupc20.sequence) - len(right)]
    dupc20_lens = [60] * 19 + [61] + [60] * 40
    dupc20_res = analyze_exon2_frameshift(
        dupc20_vntr,
        right,
        repeat_chain=dupc20.chain,
        repeat_lengths=dupc20_lens,
        repeats_dict=full_config["repeats"],
    )
    assert dupc20_res.reading_frame_shift == "+1_mod3"
    assert dupc20_res.produces_muc1_fs is True
    assert dupc20_res.ptc_in_exon2 is True
    assert dupc20_res.ptc_offset_post_vntr_bp == MUC1FS_PTC_OFFSET_BP
    assert dupc20_res.premature_stop_before_canonical_ptc is False
    assert dupc20_res.frameshift_repeat_index == 20
    assert dupc20_res.downstream_frameshifted_repeats == 40
    assert dupc20_res.muc1_fs_vntr_aa == 800
    assert dupc20_res.post_vntr_fs_tail_aa == 31
    assert dupc20_res.muc1_fs_translated_aa == 831
    assert dupc20_res.fs_peptide_tail == MUC1FS_TAIL_AA
    assert dupc20_res.total_mutant_protein_aa == EXON1_EXON2_5P_AA_SHORT + 1231

    # 4. Non-canonical +2_mod3 (-1 bp deletion in r20): must NOT produce MUC1-fs
    del1_vntr = wt_vntr[: 19 * 60 + 58] + wt_vntr[19 * 60 + 59 :]
    del1_lens = [60] * 19 + [59] + [60] * 40
    del1_res = analyze_exon2_frameshift(
        del1_vntr,
        right,
        repeat_chain=wt.chain,
        repeat_lengths=del1_lens,
        repeats_dict=full_config["repeats"],
    )
    assert del1_res.reading_frame_shift == "+2_mod3"
    assert del1_res.produces_muc1_fs is False
    assert del1_res.ptc_in_exon2 is False
    assert del1_res.ptc_offset_post_vntr_bp is None
    assert del1_res.muc1_fs_vntr_aa == 0
    assert del1_res.muc1_fs_translated_aa == 0


def test_exon2_frameshift_edge_cases_premature_stop_and_compound_indels(full_config: dict) -> None:
    """Premature +1 nonsense SNP, Repeat-1 upstream stop, and compound frame-restoring indels."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    # 1. Repeat 1 +1 insertion upstream of pos 45 hits internal Repeat 1 TGA (pos 45..47)
    wt = _build_uniform_x_haplotype(full_config, n_repeats=30)
    wt_vntr = wt.sequence[len(left) : len(wt.sequence) - len(right)]
    rep1_ins = wt_vntr[:10] + "C" + wt_vntr[10:]
    rep1_res = analyze_exon2_frameshift(
        rep1_ins,
        right,
        repeat_chain=wt.chain,
        repeat_lengths=[61] + [60] * 29,
        repeats_dict=full_config["repeats"],
    )
    assert rep1_res.reading_frame_shift == "+1_mod3"
    assert rep1_res.ptc_in_exon2 is True
    assert rep1_res.ptc_offset_post_vntr_bp is not None and rep1_res.ptc_offset_post_vntr_bp < 0
    assert rep1_res.premature_stop_before_canonical_ptc is True
    assert rep1_res.produces_muc1_fs is False
    assert rep1_res.muc1_fs_translated_aa == 0

    # 2. Premature internal +1-frame nonsense SNP downstream of dupC@15
    dupc15 = _build_uniform_x_haplotype(full_config, n_repeats=30, mut_pos=15, mut_name="dupC")
    dupc15_vntr = dupc15.sequence[len(left) : len(dupc15.sequence) - len(right)]
    # In +1 frame after dupC@15, codon boundary inside repeat 20 (0-based idx 19) is at 19*60 + 1 + 2 = 1143
    stop_pos = 19 * 60 + 3
    nonsense_vntr = dupc15_vntr[:stop_pos] + "TGA" + dupc15_vntr[stop_pos + 3 :]
    nonsense_res = analyze_exon2_frameshift(
        nonsense_vntr,
        right,
        repeat_chain=dupc15.chain,
        repeat_lengths=[60] * 14 + [61] + [60] * 15,
        repeats_dict=full_config["repeats"],
    )
    assert nonsense_res.reading_frame_shift == "+1_mod3"
    assert nonsense_res.premature_stop_before_canonical_ptc is True
    assert nonsense_res.produces_muc1_fs is False

    # 3. Compound frame-restoring indels: +1 at r10 and -1 at r20 -> net 0 mod 3 (in_frame)
    comp_vntr = (
        wt_vntr[: 9 * 60 + 59] + "C" + wt_vntr[9 * 60 + 59 : 19 * 60 + 58] + wt_vntr[19 * 60 + 59 :]
    )
    comp_lens = [60] * 9 + [61] + [60] * 9 + [59] + [60] * 10
    comp_res = analyze_exon2_frameshift(
        comp_vntr,
        right,
        repeat_chain=wt.chain,
        repeat_lengths=comp_lens,
        repeats_dict=full_config["repeats"],
    )
    assert comp_res.reading_frame_shift == "in_frame"
    assert comp_res.produces_muc1_fs is False

    # 4. delGCCCA (-5 bp ≡ +1 mod 3) at r20 starts frameshift at codon 0 of r20
    delg = _build_uniform_x_haplotype(full_config, n_repeats=40, mut_pos=20, mut_name="delGCCCA")
    delg_vntr = delg.sequence[len(left) : len(delg.sequence) - len(right)]
    delg_lens = [60] * 19 + [55] + [60] * 20
    delg_res = analyze_exon2_frameshift(
        delg_vntr,
        right,
        repeat_chain=delg.chain,
        repeat_lengths=delg_lens,
        repeats_dict=full_config["repeats"],
    )
    assert delg_res.produces_muc1_fs is True
    assert delg_res.frameshift_repeat_index == 20
    assert delg_res.downstream_frameshifted_repeats == 20
    assert delg_res.muc1_fs_vntr_aa == 418  # 18 aa in r20 + 20 * 20 aa downstream
    assert delg_res.post_vntr_fs_tail_aa == 31
    assert delg_res.muc1_fs_translated_aa == 449


def test_late_vntr_dupc55_toxic_detection_and_stats_parity(
    full_config: dict, tmp_path: Path
) -> None:
    """Regression: 60u dupC@55 must flag toxic=1.0 and emit matching stats in both JSONs."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    mut_hr = _build_uniform_x_haplotype(full_config, n_repeats=60, mut_pos=55, mut_name="dupC")
    wt_hr = _build_uniform_x_haplotype(full_config, n_repeats=45)

    # 1. Direct simulation_statistics output
    sim_stats = generate_simulation_statistics(
        start_time=0.0,
        end_time=1.0,
        simulation_results=[mut_hr, wt_hr],
        config=full_config,
        mutation_info={"mutation_name": "dupC", "mutation_targets": ["1,55"]},
    )
    sim_fs = sim_stats["muc1_fs_summary"]
    assert sim_fs["produces_muc1_fs"] is True
    assert sim_fs["reading_frame_shift"] == "+1_mod3"
    assert sim_fs["frameshift_repeat_index"] == 55
    assert sim_fs["downstream_frameshifted_repeats"] == 5
    assert sim_fs["muc1_fs_vntr_aa"] == 100
    assert sim_fs["post_vntr_fs_tail_aa"] == 31
    assert sim_fs["muc1_fs_translated_aa"] == 131
    assert sim_fs["total_vntr_aa"] == 1200
    assert sim_fs["mut_allele_repeats"] == 60
    assert sim_fs["wt_allele_repeats"] == 45
    assert sim_fs["ptc_in_exon2"] is True
    assert sim_fs["ptc_offset_post_vntr_bp"] == MUC1FS_PTC_OFFSET_BP
    assert sim_fs["exploratory_research_use_only"] is True

    # 2. Standalone ORF analysis on the same FASTA (no chain metadata)
    fa_path = tmp_path / "late_dupc55.fa"
    fa_path.write_text(f">hap1\n{mut_hr.sequence}\n>hap2\n{wt_hr.sequence}\n", encoding="utf-8")
    run_orf_analysis_standalone(
        input_fasta=str(fa_path),
        out_dir=str(tmp_path),
        out_base="late_dupc55",
        orf_min_aa=100,
        orf_aa_prefix="MTSSV",
        left_const=left,
        right_const=right,
        toxic_config=full_config["toxic_protein_detection"],
        repeats_dict=full_config["repeats"],
    )
    orf_stats = json.loads((tmp_path / "late_dupc55.orf_stats.json").read_text(encoding="utf-8"))
    fs_stats = json.loads((tmp_path / "late_dupc55.muc1_fs_stats.json").read_text(encoding="utf-8"))

    # orf_stats.json must stay a flat dict[orf_header, metrics] for backwards compatibility.
    assert "muc1_fs_summary" not in orf_stats
    assert all("toxic_flag" in m for m in orf_stats.values())

    # Mutant ORF must now be flagged toxic (fixing the late-VNTR false negative!)
    hap1_orfs = [v for k, v in orf_stats.items() if k.startswith("hap1_ORF.")]
    hap2_orfs = [v for k, v in orf_stats.items() if k.startswith("hap2_ORF.")]
    assert len(hap1_orfs) == 1
    assert len(hap2_orfs) == 1
    assert hap1_orfs[0]["toxic_flag"] == 1.0
    assert hap2_orfs[0]["toxic_flag"] == 0.0

    # Both per-ORF exon2_frameshift and companion muc1_fs_stats.json must match simulation_stats.json.
    for key in (
        "produces_muc1_fs",
        "reading_frame_shift",
        "frameshift_repeat_index",
        "downstream_frameshifted_repeats",
        "muc1_fs_vntr_aa",
        "muc1_fs_translated_aa",
        "post_vntr_fs_tail_aa",
        "total_vntr_aa",
        "wt_allele_repeats",
        "mut_allele_repeats",
        "ptc_in_exon2",
        "ptc_offset_post_vntr_bp",
        "exploratory_research_use_only",
    ):
        assert fs_stats[key] == sim_fs[key], (
            f"Mismatch on companion {key}: {fs_stats[key]} vs sim={sim_fs[key]}"
        )
        assert hap1_orfs[0]["exon2_frameshift"][key] == sim_fs[key], (
            f"Mismatch on per-ORF {key}: {hap1_orfs[0]['exon2_frameshift'][key]} vs sim={sim_fs[key]}"
        )


def test_late_vntr_toxic_detector_without_tail_avoids_wt_dilution() -> None:
    """Even without the C-terminal tail, post-frameshift scoring avoids WT-prefix dilution."""
    wt_repeat_aa = "AHGVTSAPDTRPAPGSTAPP"
    fs_repeat_aa = "SPRCHLGPGHQAGPGLHRPP"
    late_fs_peptide = wt_repeat_aa * 52 + fs_repeat_aa * 3
    wt_peptide = wt_repeat_aa * 55

    late_res = detect_toxic_protein_in_sequence(late_fs_peptide, expected_repeat_count=10)
    wt_res = detect_toxic_protein_in_sequence(wt_peptide, expected_repeat_count=10)
    assert late_res["repeat_count"] == 3
    assert late_res["toxic_flag"] == 1.0
    assert wt_res["toxic_flag"] == 0.0


def test_sweep_mutation_positions_cli_auto_and_explicit(tmp_path: Path) -> None:
    """--sweep-mutation-positions spans tertiles + 780 aa boundary on a constant VNTR template."""
    runner = CliRunner()

    # 1. Auto sweep on an 80/50 diploid VNTR (780 aa boundary = 80 - 39 = repeat 41)
    auto_dir = tmp_path / "sweep_auto"
    res = runner.invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--fixed-lengths",
            "80",
            "--fixed-lengths",
            "50",
            "--mutation-name",
            "dupC",
            "--sweep-mutation-positions",
            "auto",
            "--seed",
            "42",
            "--out-base",
            "sw",
            "--out-dir",
            str(auto_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads((auto_dir / "sw.sweep_summary.json").read_text(encoding="utf-8"))
    assert summary["exploratory_research_use_only"] is True
    positions = summary["positions"]
    assert len(positions) >= 5
    aa_lengths = [p["muc1_fs_vntr_aa"] for p in positions]
    # Monotonically decreasing MUC1-fs length as repeat index increases, spanning 780 aa!
    assert aa_lengths == sorted(aa_lengths, reverse=True)
    assert max(aa_lengths) > 780
    assert min(aa_lengths) < 780
    assert all(p["produces_muc1_fs"] is True for p in positions)
    assert all(p["wt_allele_repeats"] == 50 and p["mut_allele_repeats"] == 80 for p in positions)

    # 2. Auto:3 sweep on haplotype 2
    exp_dir = tmp_path / "sweep_auto_hap2"
    res2 = runner.invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--fixed-lengths",
            "80",
            "--fixed-lengths",
            "50",
            "--mutation-name",
            "dupC",
            "--sweep-mutation-positions",
            "2:auto:3",
            "--seed",
            "42",
            "--out-base",
            "sw2",
            "--out-dir",
            str(exp_dir),
        ],
    )
    assert res2.exit_code == 0, res2.output
    summary2 = json.loads((exp_dir / "sw2.sweep_summary.json").read_text(encoding="utf-8"))
    assert len(summary2["positions"]) == 3
    assert all(p["target"].startswith("2,") for p in summary2["positions"])
    assert all(
        p["mut_allele_repeats"] == 50 and p["wt_allele_repeats"] == 80
        for p in summary2["positions"]
    )

    # 3. Explicit position list reusing valid positions discovered in auto sweep
    chosen_reps = ",".join(str(p["frameshift_repeat_index"]) for p in positions[:2])
    explicit_dir = tmp_path / "sweep_explicit"
    res3 = runner.invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--fixed-lengths",
            "80",
            "--fixed-lengths",
            "50",
            "--mutation-name",
            "dupC",
            "--sweep-mutation-positions",
            chosen_reps,
            "--seed",
            "42",
            "--out-base",
            "sw3",
            "--out-dir",
            str(explicit_dir),
        ],
    )
    assert res3.exit_code == 0, res3.output
    summary3 = json.loads((explicit_dir / "sw3.sweep_summary.json").read_text(encoding="utf-8"))
    assert [p["frameshift_repeat_index"] for p in summary3["positions"]] == [
        p["frameshift_repeat_index"] for p in positions[:2]
    ]

    # 3. Validation errors: missing --mutation-name or conflicting --mutation-targets
    bad1 = runner.invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--fixed-lengths",
            "40",
            "--sweep-mutation-positions",
            "auto",
            "--out-dir",
            str(tmp_path / "bad1"),
        ],
    )
    assert bad1.exit_code != 0

    bad2 = runner.invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--fixed-lengths",
            "40",
            "--mutation-name",
            "dupC",
            "--mutation-targets",
            "1,10",
            "--sweep-mutation-positions",
            "auto",
            "--out-dir",
            str(tmp_path / "bad2"),
        ],
    )
    assert bad2.exit_code != 0


def test_exon2_no_intronic_readthrough_on_simulated_wt(full_config: dict) -> None:
    """Spliced Exon-2 stops cleanly at right[:324] before Intron-2 GTGAGT."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    assert right[EXON2_3P_LEN_BP : EXON2_3P_LEN_BP + 6] == "GTGAGT"

    hrs = simulate_diploid(full_config, fixed_lengths=[40, 55], rng=random.Random(7))
    fs_list = [
        analyze_exon2_frameshift(
            hr.sequence[len(left) : len(hr.sequence) - len(right)],
            right,
            repeat_chain=hr.chain,
            repeat_lengths=[60] * len(hr.chain),
            repeats_dict=full_config["repeats"],
        )
        for hr in hrs
    ]
    summary = summarize_diploid_frameshift(fs_list)
    assert summary["produces_muc1_fs"] is False
    assert summary["ptc_in_exon2"] is False
    assert summary["mut_allele_repeats"] is None
    assert summary["wt_allele_repeats"] == 40


def test_dp_segmentation_avoids_repeat7_phase_lock_across_mutations_and_snps(
    full_config: dict,
) -> None:
    """DP segmentation must never lock onto shifted Repeat 7 (+42 bp) on mutations/SNPs."""
    from itertools import pairwise

    from muc_one_up.analysis.frameshift import segment_vntr_unit_bounds

    repeats = full_config["repeats"]
    repeat_seqs = {s.upper() for s in repeats.values()}
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    # 1. delGCCCA (55 bp), bigDel (34 bp), ins25bp (85 bp), dupA (61 bp) on X+X
    for mut_name, expected_len in [
        ("delGCCCA", 55),
        ("bigDel", 34),
        ("ins25bp", 85),
        ("dupA", 61),
    ]:
        hr = _build_uniform_x_haplotype(full_config, n_repeats=16, mut_pos=8, mut_name=mut_name)
        vntr = hr.sequence[len(left) : len(hr.sequence) - len(right)]
        bounds = segment_vntr_unit_bounds(vntr, repeat_seqs, unit_len=60)
        unit_lens = [b - a for a, b in pairwise(bounds)]
        assert unit_lens == [60] * 7 + [expected_len] + [60] * 8, mut_name

    # 2. Single SNP at pos 10 inside X flanked by X+X
    x_seq = repeats["X"].upper()
    alt = "T" if x_seq[10] != "T" else "A"
    snp_x = x_seq[:10] + alt + x_seq[11:]
    vntr_snp = "".join(
        [repeats[s] for s in ["1", "2", "3", "4", "5", "X"]]
        + [snp_x]
        + [repeats[s] for s in ["X", "X", "6", "7", "8", "9"]]
    )
    assert segment_vntr_unit_bounds(vntr_snp, repeat_seqs, unit_len=60) == list(
        range(0, 13 * 60 + 1, 60)
    )

    # 3. Multi-mutation delGCCCA@8 + dupC@11 must keep exact unit bounds
    hr_base = _build_uniform_x_haplotype(full_config, n_repeats=16)
    m1, _ = apply_mutations(full_config, [hr_base], "delGCCCA", [MutationTarget(1, 8)])
    m2, _ = apply_mutations(full_config, m1, "dupC", [MutationTarget(1, 11)])
    vntr_multi = m2[0].sequence[len(left) : len(m2[0].sequence) - len(right)]
    bounds_m = segment_vntr_unit_bounds(vntr_multi, repeat_seqs, unit_len=60)
    assert [b - a for a, b in pairwise(bounds_m)] == ([60] * 7 + [55, 60, 60, 61] + [60] * 5)


@pytest.mark.parametrize(
    ("repeat_sym", "mut_name"),
    [("A", "insC_pos23"), ("A", "ins25bp"), ("C", "ins16bp"), ("X", "dupA")],
)
def test_fasta_only_frameshift_matches_chain_on_interior_insertions(
    full_config: dict, repeat_sym: str, mut_name: str
) -> None:
    """FASTA-only analyze_exon2_frameshift must match chain-based muc1_fs_vntr_aa."""
    repeats = full_config["repeats"]
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    syms = ["1", "2", "3", "4", "5", "X", "X", repeat_sym, "X", "X", "X", "X", "6", "7", "8", "9"]
    hr = HaplotypeResult(
        left + "".join(repeats[s] for s in syms) + right, [RepeatUnit(s) for s in syms]
    )
    mut_hr = apply_mutations(full_config, [hr], mut_name, [MutationTarget(1, 8)])[0][0]
    vntr = mut_hr.sequence[len(left) : len(mut_hr.sequence) - len(right)]

    r_chain = analyze_exon2_frameshift(
        vntr,
        right,
        repeat_chain=mut_hr.chain,
        repeat_lengths=mut_hr._repeat_lengths,
        repeats_dict=repeats,
    )
    r_fasta = analyze_exon2_frameshift(vntr, right, repeats_dict=repeats)
    assert r_fasta == r_chain


def test_repeat9_final_base_snp_preserves_produces_muc1_fs(full_config: dict) -> None:
    """A SNP at vntr[-1] (A->G) changes the junction codon S->G but keeps the 30-aa MUC1-fs tail."""
    from muc_one_up.analysis.frameshift import MUC1FS_TAIL_CORE_AA

    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    dupc = _build_uniform_x_haplotype(full_config, n_repeats=30, mut_pos=15, mut_name="dupC")
    vntr = dupc.sequence[len(left) : len(dupc.sequence) - len(right)]
    assert vntr[-1].upper() == "A"
    vntr_snp = vntr[:-1] + "G"

    res = analyze_exon2_frameshift(
        vntr_snp,
        right,
        repeat_chain=dupc.chain,
        repeat_lengths=[60] * 14 + [61] + [60] * 15,
        repeats_dict=full_config["repeats"],
    )
    assert res.produces_muc1_fs is True
    assert res.ptc_offset_post_vntr_bp == MUC1FS_PTC_OFFSET_BP
    assert res.fs_peptide_tail == "G" + MUC1FS_TAIL_CORE_AA
    assert res.muc1_fs_vntr_aa == 300


def test_non_muc1_fasta_emits_no_fabricated_exon2_frameshift(
    full_config: dict, tmp_path: Path
) -> None:
    """An unrelated >=20 kb FASTA without Exon-2 GTGAGT must not emit MUC1-fs stats."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    fa = tmp_path / "non_muc1.fa"
    fa.write_text(">rec1\nATG" + ("GCT" * 7000) + "TAA\n", encoding="utf-8")

    run_orf_analysis_standalone(
        input_fasta=str(fa),
        out_dir=str(tmp_path),
        out_base="non_muc1",
        orf_min_aa=100,
        left_const=left,
        right_const=right,
        toxic_config=full_config["toxic_protein_detection"],
        repeats_dict=full_config["repeats"],
    )
    assert not (tmp_path / "non_muc1.muc1_fs_stats.json").exists()
    orf_stats = json.loads((tmp_path / "non_muc1.orf_stats.json").read_text(encoding="utf-8"))
    assert orf_stats and all("exon2_frameshift" not in m for m in orf_stats.values())


def test_sweep_mutation_positions_works_with_mutated_structure_file(tmp_path: Path) -> None:
    """Sweeping a mutated structure file with '# mutation:' and 'Xm' must clear stale markers."""
    hap1_units = ["1", "2", "3", "4", "5"] + ["X"] * 4 + ["Xm"] + ["X"] * 10 + ["6", "7", "8", "9"]
    struct_file = tmp_path / "mutated.vntr_structure.txt"
    struct_file.write_text(
        "# mutation: dupC targets: 1,10\n"
        "haplotype_1\t" + "-".join(hap1_units) + "\n"
        "haplotype_2\t"
        + "-".join(["1", "2", "3", "4", "5"] + ["X"] * 12 + ["6", "7", "8", "9"])
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "sweep_from_struct"
    res = CliRunner().invoke(
        cli,
        [
            "--config",
            str(CONFIG_PATH),
            "simulate",
            "--input-structure",
            str(struct_file),
            "--mutation-name",
            "dupC",
            "--sweep-mutation-positions",
            "8,12",
            "--output-structure",
            "--out-base",
            "ss",
            "--out-dir",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads((out_dir / "ss.sweep_summary.json").read_text(encoding="utf-8"))
    assert [p["frameshift_repeat_index"] for p in summary["positions"]] == [8, 12]

    # Verify stale Xm at repeat 10 did NOT leak into simulation_stats.json or vntr_structure.txt
    for sim_idx, target_rep in ((1, 8), (2, 12)):
        stats = json.loads(
            (out_dir / f"ss.{sim_idx:03d}.simulation_stats.json").read_text(encoding="utf-8")
        )
        hap1_stats = stats["haplotype_statistics"][0]
        assert hap1_stats["mutant_repeat_count"] == 1
        assert hap1_stats["mutation_details"] == [{"position": target_rep, "repeat": "X"}]
        struct_txt = (out_dir / f"ss.{sim_idx:03d}.vntr_structure.txt").read_text(encoding="utf-8")
        hap1_line = next(line for line in struct_txt.splitlines() if line.startswith("haplotype_1"))
        tokens = hap1_line.split("\t")[1].split("-")
        assert tokens.count("Xm") == 1
        assert tokens[target_rep - 1] == "Xm"


def test_left_trimmed_wt_fasta_rejected_by_left_flank_guard(
    full_config: dict, tmp_path: Path
) -> None:
    """A 59-bp left-trimmed WT haplotype must NOT emit false-positive MUC1-fs stats."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    wt = _build_uniform_x_haplotype(full_config, n_repeats=30)
    wt_vntr = wt.sequence[len(left) : len(wt.sequence) - len(right)]
    trimmed_seq = left[59:] + wt_vntr + right
    fa = tmp_path / "trimmed_wt.fa"
    fa.write_text(f">trimmed_wt\n{trimmed_seq}\n", encoding="utf-8")

    run_orf_analysis_standalone(
        input_fasta=str(fa),
        out_dir=str(tmp_path),
        out_base="trimmed_wt",
        orf_min_aa=100,
        left_const=left,
        right_const=right,
        toxic_config=full_config["toxic_protein_detection"],
        repeats_dict=full_config["repeats"],
    )
    assert not (tmp_path / "trimmed_wt.muc1_fs_stats.json").exists()
    orf_stats = json.loads((tmp_path / "trimmed_wt.orf_stats.json").read_text(encoding="utf-8"))
    assert all("exon2_frameshift" not in m for m in orf_stats.values())


def test_orf_stats_attaches_exon2_frameshift_only_to_forward_vntr_orfs(
    full_config: dict, tmp_path: Path
) -> None:
    """Without orf_aa_prefix, flanking and reverse-strand ORFs must not receive exon2_frameshift."""
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]
    mut_hr = _build_uniform_x_haplotype(full_config, n_repeats=30, mut_pos=15, mut_name="dupC")
    wt_hr = _build_uniform_x_haplotype(full_config, n_repeats=25)
    fa = tmp_path / "diploid_all_orfs.fa"
    fa.write_text(f">hap1\n{mut_hr.sequence}\n>hap2\n{wt_hr.sequence}\n", encoding="utf-8")

    run_orf_analysis_standalone(
        input_fasta=str(fa),
        out_dir=str(tmp_path),
        out_base="all_orfs",
        orf_min_aa=100,
        orf_aa_prefix=None,
        left_const=left,
        right_const=right,
        toxic_config=full_config["toxic_protein_detection"],
        repeats_dict=full_config["repeats"],
    )
    orf_stats = json.loads((tmp_path / "all_orfs.orf_stats.json").read_text(encoding="utf-8"))
    rev_orfs = {k: v for k, v in orf_stats.items() if "(-)" in k}
    tagged_orfs = {k: v for k, v in orf_stats.items() if "exon2_frameshift" in v}
    assert rev_orfs, "expected reverse-strand ORFs when orf_aa_prefix is None"
    assert all("exon2_frameshift" not in v for v in rev_orfs.values())
    # Only forward VNTR-overlapping ORFs are tagged, never distant flanking ORFs
    assert tagged_orfs and len(tagged_orfs) < len(orf_stats)
    assert all("(+)" in k for k in tagged_orfs)
    assert any(
        v["toxic_flag"] == 1.0 and v["exon2_frameshift"]["produces_muc1_fs"]
        for v in tagged_orfs.values()
    )


def test_dp_tail_never_splits_through_unreachable_canonical_anchor(full_config: dict) -> None:
    """1-2-3-4-5 + X_snp5 + X_dupC (421 bp) must not split tail at shifted Repeat 7 (+42)."""
    from itertools import pairwise

    from muc_one_up.analysis.frameshift import segment_vntr_unit_bounds

    repeats = full_config["repeats"]
    repeat_seqs = {s.upper() for s in repeats.values()}
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    x_seq = repeats["X"].upper()
    alt = "T" if x_seq[5] != "T" else "A"
    x_snp5 = x_seq[:5] + alt + x_seq[6:]
    hr_x = HaplotypeResult(left + x_seq + right, [RepeatUnit("X")])
    x_dupc_full = apply_mutations(full_config, [hr_x], "dupC", [MutationTarget(1, 1)])[0][
        0
    ].sequence
    x_dupc = x_dupc_full[len(left) : len(x_dupc_full) - len(right)]

    vntr = "".join(repeats[s] for s in ["1", "2", "3", "4", "5"]) + x_snp5 + x_dupc
    bounds = segment_vntr_unit_bounds(vntr, repeat_seqs, unit_len=60)
    assert [b - a for a, b in pairwise(bounds)] == [60, 60, 60, 60, 60, 121]


def test_closest_canonical_repeat_handles_cooccurring_snp_and_dupc(full_config: dict) -> None:
    """Co-occurring SNP at pos 5 + dupC in X must still resolve WT repeat X, not '5'."""
    repeats = full_config["repeats"]
    left = full_config["constants"]["hg38"]["left"]
    right = full_config["constants"]["hg38"]["right"]

    dupc = _build_uniform_x_haplotype(full_config, n_repeats=16, mut_pos=8, mut_name="dupC")
    vntr = dupc.sequence[len(left) : len(dupc.sequence) - len(right)]
    snp_offset = 7 * 60 + 5
    alt = "T" if vntr[snp_offset] != "T" else "A"
    vntr_snp_dupc = vntr[:snp_offset] + alt + vntr[snp_offset + 1 :]

    r_chain = analyze_exon2_frameshift(
        vntr_snp_dupc,
        right,
        repeat_chain=dupc.chain,
        repeat_lengths=dupc._repeat_lengths,
        repeats_dict=repeats,
    )
    r_fasta = analyze_exon2_frameshift(vntr_snp_dupc, right, repeats_dict=repeats)
    assert r_fasta.frameshift_repeat_index == r_chain.frameshift_repeat_index == 8
    assert r_fasta.muc1_fs_vntr_aa == r_chain.muc1_fs_vntr_aa
