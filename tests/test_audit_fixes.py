"""Regression tests for verified Wave-1 audit fixes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from muc_one_up.bioinformatics.reference_validation import validate_reference_for_assembly
from muc_one_up.cli.analysis import write_simulation_statistics
from muc_one_up.cli.click_main import cli
from muc_one_up.cli.config import process_mutation_config
from muc_one_up.config import load_config
from muc_one_up.config_fingerprint import compute_config_fingerprint
from muc_one_up.exceptions import MucOneUpError, ValidationError
from muc_one_up.read_simulation import _resolve_alignment_reference
from muc_one_up.read_simulator.amplicon_common import (
    extract_and_prepare_amplicons,
    vntr_unit_bounds,
)
from muc_one_up.read_simulator.parsers.ont_parser import parse_nanosim_reads
from muc_one_up.read_simulator.utils.bed import BedError, create_non_vntr_bed_from_capture
from muc_one_up.read_simulator.utils.common_utils import check_external_tools
from muc_one_up.read_simulator.utils.fastq_utils import iter_fastq, validate_fastq
from muc_one_up.read_simulator.vntr_efficiency import VNTREfficiencyError
from muc_one_up.type_defs import HaplotypeResult, MutationTarget, RepeatUnit


def test_vntr_unit_bounds_multi_mutation_does_not_collapse():
    """Two mutations separated by canonical units must not merge intervening units."""
    a = "GCCCAC" + "A" * 54
    b = "GCCCAC" + "C" * 54
    mut1 = a + "C"  # 61 bp
    mut2 = b[:-2]  # 58 bp
    config = {"repeats": {"a": a, "b": b}, "constants": {"left": "TTT", "right": "TTT"}}
    # 7 units: a, mut1, a, b, mut2, a, b -> 8 boundaries
    hap = "TTT" + a + mut1 + a + b + mut2 + a + b + "TTT"
    bounds = vntr_unit_bounds([hap], [hap[1:-1]], config)[0]
    assert len(bounds) == 8
    unit_lens = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    assert unit_lens == [60, 61, 60, 60, 58, 60, 60]


def test_extract_and_prepare_amplicons_skips_templates_when_disabled(tmp_path: Path):
    from Bio.Seq import Seq

    fwd = "GGAGAAAAGGAGACTTCGGCTACCCAG"
    rev = "GCCGTTGTGCACCAGAGTAGAAGCTGA"
    rev_rc = str(Seq(rev).reverse_complement())
    seq1 = "A" * 20 + fwd + ("ACGT" * 20) + rev_rc + "T" * 20
    seq2 = "A" * 20 + fwd + ("ACGT" * 30) + rev_rc + "T" * 20
    fa = tmp_path / "dip.fa"
    fa.write_text(f">hap1\n{seq1}\n>hap2\n{seq2}\n")

    work = tmp_path / "work"
    work.mkdir()
    prep = extract_and_prepare_amplicons(
        input_fa=str(fa),
        forward_primer=fwd,
        reverse_primer=rev,
        total_coverage=10,
        work_dir=work,
        seed=7,
        generate_templates=False,
    )
    assert prep.allele_templates == []
    assert list(work.glob("template_hap*.fa")) == []
    assert list(work.glob("amplicon_hap*.fa")) == []
    assert len(prep.amplicon_sequences) == 2
    assert prep.haplotype_sequences == [seq1, seq2]


def test_pacbio_reference_validation_checks_map_hifi_preset(tmp_path: Path):
    ref = tmp_path / "hg38.fa"
    ref.write_text(">chr1\nACGT\n")
    (tmp_path / "hg38.fa.fai").write_text("chr1\t4\t6\t4\t5\n")
    (tmp_path / "hg38.fa.map-hifi.mmi").write_text("idx")
    cfg = {
        "reference_assembly": "hg38",
        "reference_genomes": {"hg38": {"fasta_path": str(ref)}},
        "read_simulation": {},
    }
    # With map-hifi.mmi present and map-ont.mmi absent, map-hifi yields zero warnings
    assert validate_reference_for_assembly(cfg, "hg38", aligner="minimap2", preset="map-hifi") == []
    assert (
        len(validate_reference_for_assembly(cfg, "hg38", aligner="minimap2", preset="map-ont")) == 1
    )

    with patch(
        "muc_one_up.read_simulator.pipeline_utils.validate_reference_for_assembly"
    ) as mock_v:
        _resolve_alignment_reference(cfg, "pacbio")
        assert mock_v.call_args.kwargs["preset"] == "map-hifi"
        _resolve_alignment_reference(cfg, "amplicon")
        assert mock_v.call_args.kwargs["preset"] == "map-hifi"
        _resolve_alignment_reference(cfg, "ont")
        assert mock_v.call_args.kwargs["preset"] == "map-ont"


def test_config_schema_accepts_nine_active_runtime_keys(tmp_path: Path):
    base_cfg = json.loads(Path("config.json").read_text())
    rs = base_cfg["read_simulation"]
    rs.update(
        {
            "output_dir": str(tmp_path),
            "human_reference_hg19": "/tmp/hg19.fa",
            "human_reference_hg38": "/tmp/hg38.fa",
            "pblat_threads": 4,
            "pblat_min_score": 90,
            "pblat_min_identity": 92,
            "binding_min": 0.6,
            "vntr_to_flanking_ratio": 1.5,
        }
    )
    rs["vntr_capture_efficiency"]["output_fastq"] = {
        "enabled": False,
        "singleton_file": None,
        "preserve_read_names": True,
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(base_cfg))
    loaded = load_config(str(cfg_path))
    assert loaded["read_simulation"]["vntr_to_flanking_ratio"] == 1.5
    assert loaded["read_simulation"]["vntr_capture_efficiency"]["output_fastq"]["enabled"] is False

    # Config fingerprint must ignore machine-specific path keys & resolved read_model.profile
    cfg_a = {
        "read_simulation": {
            "output_dir": "/a/out",
            "human_reference_hg38": "/a/hg38.fa",
            "sample_bam": "/a/s.bam",
        },
        "read_model": {"profile": "/a/prof.json", "name": "p", "sha256": "0" * 64},
    }
    cfg_b = {
        "read_simulation": {
            "output_dir": "/b/out",
            "human_reference_hg38": "/b/hg38.fa",
            "sample_bam": "/b/s.bam",
        },
        "read_model": {"profile": "/b/other/prof.json", "name": "p", "sha256": "0" * 64},
    }
    assert compute_config_fingerprint(cfg_a) == compute_config_fingerprint(cfg_b)


def test_dual_mutation_mode_validation_and_resolved_targets(tmp_path: Path):
    for bad in ("normal,dupC,insG", "normal,", "normal, "):
        args = SimpleNamespace(mutation_name=bad, mutation_targets=None)
        with pytest.raises(ValidationError, match="exactly two"):
            process_mutation_config(args, None)

    cfg = {
        "constants": {"hg38": {"left": "AAAA", "right": "TTTT"}},
        "repeats": {"1": "CCC", "X": "GGG", "9": "AAA"},
        "reference_assembly": "hg38",
    }
    res = [
        HaplotypeResult("AAAACCCGGGAAATTTT", [RepeatUnit("1"), RepeatUnit("X"), RepeatUnit("9")])
    ]
    mut_res = [
        HaplotypeResult(
            "AAAACCCGGGGAAATTTT",
            [RepeatUnit("1"), RepeatUnit("X", mutated=True), RepeatUnit("9")],
        )
    ]
    args = SimpleNamespace(mutation_name="normal,dupC", mutation_targets=None)
    write_simulation_statistics(
        args=args,
        config=cfg,
        out_dir=str(tmp_path),
        out_base="dual",
        sim_index=1,
        iteration_start=0.0,
        iteration_end=1.0,
        results=res,
        mutated_results=mut_res,
        dual_mutation_mode=True,
        mutation_pair=["normal", "dupC"],
        applied_snp_info_normal=None,
        applied_snp_info_mut=None,
        mutation_positions=[MutationTarget(1, 2)],
    )
    mut_stats = json.loads((tmp_path / "dual.001.mut.simulation_stats.json").read_text())
    assert mut_stats["mutation_info"] == {"mutation_name": "dupC", "mutation_targets": ["1,2"]}


def test_ont_parser_supports_gzip_and_header_descriptions(tmp_path: Path):
    fq_gz = tmp_path / "reads.fastq.gz"
    with gzip.open(fq_gz, "wt") as fh:
        fh.write("@haplotype_1_500_aligned_0_F_10_100_5 extra description\nACGT\n+\nIIII\n")
    origins = parse_nanosim_reads(str(fq_gz))
    assert len(origins) == 1
    assert origins[0].read_id == "haplotype_1_500_aligned_0_F_10_100_5"
    assert origins[0].haplotype == 1
    assert origins[0].ref_start == 500
    assert origins[0].ref_end == 600

    assert validate_fastq(fq_gz, check_quality=True) is True
    assert list(iter_fastq(fq_gz)) == [("haplotype_1_500_aligned_0_F_10_100_5", "ACGT", "IIII")]


def test_snapshot_validate_accepts_gzipped_fasta(tmp_path: Path):
    fa_gz = tmp_path / "sample.fa.gz"
    out_json = tmp_path / "snapshot.json"
    with gzip.open(fa_gz, "wt") as fh:
        fh.write(">hap1\n" + "ACGT" * 50 + "\n")
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "--config",
            "config.json",
            "analyze",
            "snapshot-validate",
            str(fa_gz),
            "--mutation",
            "dupC",
            "--output",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out_json.read_text())
    assert "hap1" in data["haplotypes"]


def test_check_external_tools_without_samtools_and_error_hierarchy(tmp_path: Path):
    assert issubclass(BedError, MucOneUpError)
    assert issubclass(VNTREfficiencyError, MucOneUpError)

    # Should not crash with KeyError when required_tools excludes samtools
    check_external_tools({"python3": "python3"}, required_tools=["python3"])

    with patch("muc_one_up.read_simulator.utils.bed.run_command") as mock_run:
        create_non_vntr_bed_from_capture(
            tmp_path / "out.bed",
            tmp_path / "cap.bed",
            tmp_path / "vntr.bed",
            bedtools_cmd="mamba run -n env bedtools",
        )
        assert mock_run.call_args.args[0][:4] == ["mamba", "run", "-n", "env"]


def test_empirical_no_align_skips_external_tool_probes_and_model_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from Bio.Seq import Seq

    from muc_one_up.read_simulator.ont_amplicon_pipeline import simulate_ont_amplicon_pipeline
    from muc_one_up.read_simulator.ont_fragment_pipeline import simulate_ont_fragment_pipeline
    from muc_one_up.read_simulator.read_profiles import resolve_read_model

    fwd = "GGAGAAAAGGAGACTTCGGCTACCCAG"
    rev = "GCCGTTGTGCACCAGAGTAGAAGCTGA"
    rev_rc = str(Seq(rev).reverse_complement())
    base_cfg = json.loads(Path("config.json").read_text())
    left = base_cfg["constants"]["hg38"]["left"]
    right = base_cfg["constants"]["hg38"]["right"]
    reps = base_cfg["repeats"]
    vntr = reps["1"] + reps["2"] + reps["X"] * 5 + reps["6"] + reps["7"] + reps["8"] + reps["9"]
    seq = left + vntr + right
    # Ensure primers exist in sequence
    assert fwd in seq and rev_rc in seq
    fa = tmp_path / "sample.fa"
    fa.write_text(f">hap1\n{seq}\n")

    amp_cfg = resolve_read_model(
        {
            **base_cfg,
            "ont_amplicon_params": {
                "coverage": 4,
                "seed": 11,
                "model_file": "NON_ONT_NAME.model",
            },
            "read_simulation": {"simulator": "ont-amplicon", "skip_alignment": True},
        },
        "ont-amplicon",
        "ont_r10_sup_amplicon_v4",
    )
    caplog.clear()
    with (
        patch(
            "muc_one_up.read_simulator.ont_amplicon_pipeline.create_pipeline_metadata"
        ) as mock_meta_amp,
    ):
        simulate_ont_amplicon_pipeline(amp_cfg, str(fa), human_reference=None)
    assert mock_meta_amp.call_args.kwargs["tools_used"] == []
    assert "does not appear to be an ONT model" not in caplog.text

    frag_cfg = resolve_read_model(
        {
            **base_cfg,
            "ont_fragment_params": {"n_reads": 4, "seed": 11},
            "read_simulation": {"simulator": "ont-fragments", "skip_alignment": True},
        },
        "ont-fragments",
        "ont_r10_genomic_v2",
    )
    with patch(
        "muc_one_up.read_simulator.ont_fragment_pipeline.create_pipeline_metadata"
    ) as mock_meta_frag:
        simulate_ont_fragment_pipeline(frag_cfg, str(fa), human_reference=None)
    assert mock_meta_frag.call_args.kwargs["tools_used"] == []
