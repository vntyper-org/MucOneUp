"""Tests for profile-gated geometric skip-sampling (skip_blake2b_v2) and multi-worker RNG."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from muc_one_up.read_simulator.amplicon_common import AmpliconPrep, simulate_truth_tracked_amplicons
from muc_one_up.read_simulator.amplicon_pipeline import simulate_amplicon_reads_pipeline
from muc_one_up.read_simulator.empirical_errors import (
    EmpiricalErrorModel,
    _cached_prot,
    _scan_prot_np,
    _scan_prot_regex,
    apply_errors,
)
from muc_one_up.read_simulator.molecule_pipeline import (
    EmpiricalSequencer,
    PbsimRun,
    _can_use_multiprocessing,
    _effective_workers,
    molecule_rng_seed,
    sequencer_for,
    simulate_molecule_reads,
)
from muc_one_up.read_simulator.molecules import HpEdit, Molecule
from muc_one_up.read_simulator.ont_amplicon_pipeline import simulate_ont_amplicon_pipeline
from muc_one_up.read_simulator.read_profiles import load_read_profile

_BASE_ERRORS = {
    "mismatch_rate": 0.008272,
    "insertion_rate": 0.005619,
    "deletion_rate": 0.004558,
    "insertion_len_pmf": {"1": 0.85, "2": 0.15},
    "deletion_len_pmf": {"1": 0.8, "2": 0.2},
    "read_error_sigma": 0.45,
}
_FALLBACK = {
    "rule": "log_odds_interpolate",
    "log_odds_slope_per_base": 0.5,
    "max_extrapolation_bases": 3,
    "generic": {"ref_len": 3, "pmf": {"-1": 0.05, "0": 0.95}},
}


def _realistic_muc1_seq() -> str:
    cfg = json.loads((Path(__file__).resolve().parents[2] / "config.json").read_text())
    repeats = list(cfg["repeats"].values())
    body = "".join(repeats[i % len(repeats)] for i in range(55))
    return cfg["constants"]["hg38"]["left"][-100:] + body + cfg["constants"]["hg38"]["right"][:100]


def test_per_base_v1_golden_behavior_and_default_rng_mode(tmp_path: Path) -> None:
    """Default rng_mode='per_base_v1' reproduces exact historical golden outputs."""
    model = EmpiricalErrorModel(
        mismatch_rate=0.008272,
        insertion_rate=0.005619,
        deletion_rate=0.004558,
        insertion_len_pmf={1: 0.85, 2: 0.15},
        deletion_len_pmf={1: 0.8, 2: 0.2},
        read_error_sigma=0.45,
    )
    assert model.rng_mode == "per_base_v1"

    seq = "ACGTCGATGCCCCCCCCAGTGCTAGCTAGCATCGAT" * 10
    read, qual = apply_errors(seq, model, random.Random(12345))
    assert (
        hashlib.sha256(f"{read}\n{qual}".encode()).hexdigest()
        == "6a63829c4d6f009ad05f5fbca63e8a80c9e8fc96ed83ff0b59cef9782719ff6e"
    )

    mols = [Molecule(i, 1 + i % 2, "full", "+-"[i % 2], seq, 0, len(seq)) for i in range(1, 21)]
    expected_fq_sha = "5795366f3e5b9828194aa070c8d20087cf16de3f5441f22c6d7fc53109bef66c"
    for workers in (1, 4):
        fq = tmp_path / f"w{workers}.fq"
        tsv = tmp_path / f"w{workers}.tsv.gz"
        EmpiricalSequencer(model, workers=workers).sequence_to_outputs(mols, fq, tsv, "g", 99)
        assert hashlib.sha256(fq.read_bytes()).hexdigest() == expected_fq_sha

    for name in (
        *(f"ont_r10_sup_amplicon_v{v}" for v in (1, 2, 3, 4, 5)),
        *(f"ont_r10_genomic_v{v}" for v in (1, 2, 3)),
    ):
        prof = load_read_profile(name)
        assert prof.errors is not None and prof.errors.rng_mode == "per_base_v1"


def test_rng_mode_validation_hash_and_for_strand() -> None:
    m1 = EmpiricalErrorModel.from_dict({**_BASE_ERRORS, "rng_mode": "per_base_v1"})
    m2 = EmpiricalErrorModel.from_dict(
        {
            **_BASE_ERRORS,
            "rng_mode": "skip_blake2b_v2",
            "strand_rates": {"-": {"deletion_rate": 0.002}},
        }
    )
    assert m1.rng_mode == "per_base_v1"
    assert m2.rng_mode == "skip_blake2b_v2"
    assert m2.for_strand("-").rng_mode == "skip_blake2b_v2"
    assert hash(m1) != hash(replace(m1, rng_mode="skip_blake2b_v2"))

    with pytest.raises(ValueError, match="rng_mode"):
        EmpiricalErrorModel.from_dict({**_BASE_ERRORS, "rng_mode": "invalid_mode"})


def test_read_profile_calibration_and_pcr_branching_schema_contract(tmp_path: Path) -> None:
    """Profile JSONs with calibration + PCR branching fields validate cleanly."""
    for cal in ("measured", "literature_parametric"):
        data = {
            "schema_version": 1,
            "name": f"p_{cal}",
            "platform": "ont",
            "calibration": cal,
            "molecules": {
                "forward_frac": 0.5,
                "stutter": {"C7|+": {"-1": 0.3, "0": 0.7}},
                "stutter_fallback": _FALLBACK,
                "pcr_stutter_mode": "cycle_branching",
                "pcr_cycles": 25,
                "pcr_cycle_efficiency": 0.88,
                "pcr_initial_templates": 20,
                "pcr_slip_rate_per_cycle": 0.009,
            },
            "errors": {**_BASE_ERRORS, "rng_mode": "skip_blake2b_v2"},
        }
        p = tmp_path / f"{cal}.json"
        p.write_text(json.dumps(data))
        profile = load_read_profile(str(p))
        assert profile.calibration == cal
        assert profile.errors is not None and profile.errors.rng_mode == "skip_blake2b_v2"

    base = {
        "schema_version": 1,
        "name": "bad",
        "platform": "ont",
        "molecules": {"forward_frac": 0.5},
    }
    bad_cases = [
        ({**base, "calibration": ""}, "calibration"),
        ({**base, "calibration": 42}, "calibration"),
        ({**base, "molecules": {"pcr_stutter_mode": "unknown"}}, "pcr_stutter_mode"),
        ({**base, "molecules": {"pcr_cycles": 0}}, "pcr_cycles"),
        ({**base, "molecules": {"pcr_cycles": True}}, "pcr_cycles"),
        ({**base, "molecules": {"pcr_initial_templates": 0}}, "pcr_initial_templates"),
        ({**base, "molecules": {"pcr_cycle_efficiency": 1.2}}, "pcr_cycle_efficiency"),
        ({**base, "molecules": {"pcr_slip_rate_per_cycle": -0.01}}, "pcr_slip_rate_per_cycle"),
    ]
    for idx, (payload, match) in enumerate(bad_cases):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=match):
            load_read_profile(str(bad_path))


def test_scan_prot_np_matches_regex_on_edge_cases() -> None:
    rng = random.Random(7)
    cases = [
        "",
        "A",
        "AG",
        "CCCCCC",
        "NNNNNN",
        "AAACCCGGGTTT",
        "AAATCCC",
        "A" + "CCC" + "t" + "GGG" + "N" * 4 + "acgt" + "TTT",
        "cccC" + "aaA" + "GG" + "TTTTT",
        "".join(rng.choice("ACGTNacgt") for _ in range(1200)),
    ]
    for seq in cases:
        for min_len in (2, 3, 5):
            p1, e1, u1 = _scan_prot_np(seq, min_len)
            p2, e2, u2 = _scan_prot_regex(seq, min_len)
            if p1 is None:
                assert p2 is None and e1 is None and e2 is None
            else:
                assert p2 is not None and e1 is not None and e2 is not None
                assert np.array_equal(p1, p2)
                assert np.array_equal(e1, e2)
                assert np.array_equal(u1[p1], u2[p2])

    # Non-ASCII fallback path works cleanly without failing encode("ascii")
    non_ascii_model = EmpiricalErrorModel(
        0.0, 0.0, 0.0, {1: 1.0}, {1: 1.0}, read_error_sigma=0.0, rng_mode="skip_blake2b_v2"
    )
    read, qual = apply_errors("ACGTüGGGTTT", non_ascii_model, random.Random(1))
    assert read == "ACGTüGGGTTT" and len(qual) == len(read)

    # Subnormal rate (log1p(-p) == -0.0 / non-finite reciprocal) must not divide by zero or overflow
    subnormal_model = EmpiricalErrorModel(
        1e-320, 0.0, 0.0, {1: 1.0}, {1: 1.0}, read_error_sigma=0.0, rng_mode="skip_blake2b_v2"
    )
    ev_sub: Counter[str] = Counter()
    read_sub, qual_sub = apply_errors("ACGTTTTGCA", subnormal_model, random.Random(1), ev_sub)
    assert read_sub == "ACGTTTTGCA" and len(qual_sub) == 10 and ev_sub["exposed"] == 6


def test_skip_mode_protects_homopolymers_and_guards_neighbors() -> None:
    clean = EmpiricalErrorModel(
        0.0, 0.0, 0.0, {1: 1.0}, {1: 1.0}, read_error_sigma=0.0, rng_mode="skip_blake2b_v2"
    )
    ev: Counter[str] = Counter()
    read, qual = apply_errors("ACGTTTTGCA", clean, random.Random(1), ev)
    assert read == "ACGTTTTGCA" and len(qual) == 10 and ev["exposed"] == 6

    # All-homopolymer sequence has zero exposed bases
    ev_hp: Counter[str] = Counter()
    read_hp, qual_hp = apply_errors("AAACCCGGGTTT", clean, random.Random(1), ev_hp)
    assert read_hp == "AAACCCGGGTTT" and len(qual_hp) == 12 and ev_hp["exposed"] == 0

    # Deletions stop at protected homopolymer runs
    deleter = EmpiricalErrorModel(
        0.0, 0.0, 0.2, {1: 1.0}, {4: 1.0}, read_error_sigma=0.0, rng_mode="skip_blake2b_v2"
    )
    seq_del = "GTACCCCCCCGT" * 200
    for seed in range(15):
        out_del, _ = apply_errors(seq_del, deleter, random.Random(seed))
        assert out_del.count("C") == seq_del.count("C")
        assert len(out_del) < len(seq_del)

    # Guarded neighbors never lengthen protected C7 run
    noisy = EmpiricalErrorModel(
        0.1,
        0.1,
        0.1,
        {1: 0.7, 2: 0.3},
        {1: 0.7, 2: 0.3},
        read_error_sigma=0.0,
        rng_mode="skip_blake2b_v2",
    )
    longest = [
        max(
            map(
                len, re.findall("C+", apply_errors("GGGTGCCCCCCCAGTGG", noisy, random.Random(s))[0])
            )
        )
        for s in range(2500)
    ]
    assert max(longest) == 7

    # Lowercase runs protected; N runs exposed; lowercase mismatches change base
    seq_mixed = ("ACGT" + "N" * 6 + "GTCA" + "c" * 6) * 400
    mm_only = EmpiricalErrorModel(
        0.1, 0.0, 0.0, {1: 1.0}, {1: 1.0}, read_error_sigma=0.0, rng_mode="skip_blake2b_v2"
    )
    out_mixed, _ = apply_errors(seq_mixed, mm_only, random.Random(4))
    n_runs = [out_mixed[i * 20 + 4 : i * 20 + 10] for i in range(400)]
    c_runs = [out_mixed[i * 20 + 14 : i * 20 + 20] for i in range(400)]
    assert sum(run != "N" * 6 for run in n_runs) > 80
    assert all(run == "c" * 6 for run in c_runs)

    lc_seq = "acgt" * 250
    out_lc, _ = apply_errors(lc_seq, mm_only, random.Random(8))
    diffs = [(a, b) for a, b in zip(lc_seq, out_lc, strict=True) if a != b]
    assert len(diffs) > 50 and all(a.upper() != b.upper() for a, b in diffs)


def test_statistical_parity_between_per_base_v1_and_skip_blake2b_v2() -> None:
    """per_base_v1 and skip_blake2b_v2 agree on exposed bases, error rates, and qualities."""
    profile = load_read_profile("ont_r10_sup_amplicon_v5")
    assert profile.errors is not None
    m_v1 = profile.errors
    m_v2 = replace(profile.errors, rng_mode="skip_blake2b_v2")
    seq = _realistic_muc1_seq()

    n_reads = 1500
    ev1: Counter[str] = Counter()
    ev2: Counter[str] = Counter()
    q_sum1 = q_sum2 = q_len1 = q_len2 = 0
    r1 = random.Random(101)
    r2 = random.Random(202)
    s1 = {s: m_v1.for_strand(s) for s in ("+", "-")}
    s2 = {s: m_v2.for_strand(s) for s in ("+", "-")}

    for idx in range(n_reads):
        strand = "+-"[idx % 2]
        read1, qual1 = apply_errors(seq, s1[strand], r1, ev1)
        read2, qual2 = apply_errors(seq, s2[strand], r2, ev2)
        q_sum1 += sum(ord(c) - 33 for c in qual1[:64])
        q_sum2 += sum(ord(c) - 33 for c in qual2[:64])
        q_len1 += min(len(qual1), 64)
        q_len2 += min(len(qual2), 64)
        assert len(read1) == len(qual1) and len(read2) == len(qual2)

    assert ev2["exposed"] == pytest.approx(ev1["exposed"], rel=0.005)
    for kind in ("mismatch", "insertion", "deletion"):
        rate1 = ev1[kind] / ev1["exposed"]
        rate2 = ev2[kind] / ev2["exposed"]
        assert rate2 == pytest.approx(rate1, rel=0.08)

    mean_q1 = q_sum1 / q_len1
    mean_q2 = q_sum2 / q_len2
    assert abs(mean_q1 - mean_q2) < 0.3


def test_skip_blake2b_v2_byte_identical_across_worker_counts(tmp_path: Path) -> None:
    """workers=1, workers=2, workers=4 produce 100% byte-identical FASTQ and truth TSV."""
    profile = load_read_profile("ont_r10_sup_amplicon_v5")
    assert profile.errors is not None
    model = replace(profile.errors, rng_mode="skip_blake2b_v2")
    seq = _realistic_muc1_seq()
    mols = [
        Molecule(
            i + 1,
            1 + i % 2,
            "smear" if i % 10 == 0 else "full",
            "+-"[i % 2],
            seq[: 2000 + (i % 50) * 10],
            0,
            2000 + (i % 50) * 10,
            (HpEdit(12, "C", 7, 6),) if i % 5 == 0 else (),
            "unit_stutter:-1:60-120" if i % 10 == 0 else "",
        )
        for i in range(400)
    ]

    fq_outputs: dict[int, bytes] = {}
    truth_outputs: dict[int, str] = {}
    for w in (1, 2, 4):
        fq = tmp_path / f"out_w{w}.fastq"
        tsv = tmp_path / f"out_w{w}.tsv.gz"
        seq_obj = EmpiricalSequencer(model, workers=w)
        count = seq_obj.sequence_to_outputs(mols, fq, tsv, "smp", 42)
        assert count == 400
        fq_outputs[w] = fq.read_bytes()
        with gzip.open(tsv, "rt") as fh:
            truth_outputs[w] = fh.read()

    assert fq_outputs[1] == fq_outputs[2] == fq_outputs[4]
    assert truth_outputs[1] == truth_outputs[2] == truth_outputs[4]

    # Streaming generator input with workers=4 must also be byte-identical to workers=1
    fq_stream = tmp_path / "stream_w4.fastq"
    tsv_stream = tmp_path / "stream_w4.tsv.gz"
    count_stream = simulate_molecule_reads(
        (m for m in mols),
        EmpiricalSequencer(model, workers=4),
        tmp_path / "work_stream",
        fq_stream,
        tsv_stream,
        "smp",
        42,
    )
    assert count_stream == 400
    assert fq_stream.read_bytes() == fq_outputs[1]
    with gzip.open(tsv_stream, "rt") as fh:
        assert fh.read() == truth_outputs[1]

    # Two-pass sequence() must also agree between workers=1 and workers=4
    w1_dir, w4_dir = tmp_path / "seq_w1", tmp_path / "seq_w4"
    w1_dir.mkdir()
    w4_dir.mkdir()
    [p1], _ = EmpiricalSequencer(model, workers=1).sequence(mols, w1_dir, 42)
    [p4], _ = EmpiricalSequencer(model, workers=4).sequence(mols, w4_dir, 42)
    assert p1.read_bytes() == p4.read_bytes()


def test_skip_blake2b_v2_tiny_batch_avoids_pool_and_handles_unseeded(tmp_path: Path) -> None:
    assert molecule_rng_seed(None, 0) is None
    assert molecule_rng_seed(7, 0) == int.from_bytes(
        hashlib.blake2b(b"7:0", digest_size=8).digest(), "big"
    )
    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="workers"):
            EmpiricalSequencer(EmpiricalErrorModel.from_dict(_BASE_ERRORS), workers=bad)  # type: ignore[arg-type]

    model = EmpiricalErrorModel.from_dict({**_BASE_ERRORS, "rng_mode": "skip_blake2b_v2"})
    mols = [Molecule(i + 1, 1, "full", "+", "ACGTACGT" * 20, 0, 160) for i in range(40)]
    with patch("muc_one_up.read_simulator.molecule_pipeline._iter_parallel_applied") as par_fn:
        fq_s = tmp_path / "tiny_s.fq"
        tsv_s = tmp_path / "tiny_s.tsv.gz"
        EmpiricalSequencer(model, workers=4).sequence_to_outputs(
            (m for m in mols), fq_s, tsv_s, "t", 5
        )
        EmpiricalSequencer(model, workers=4).sequence_to_outputs(
            mols, tmp_path / "tiny_l.fq", tmp_path / "tiny_l.tsv.gz", "t", 5
        )
        par_fn.assert_not_called()
    assert fq_s.read_bytes() == (tmp_path / "tiny_l.fq").read_bytes()

    # Multi-threaded + <stdin> safely falls back to sequential without BrokenProcessPool
    fake_main = SimpleNamespace(__file__="<stdin>")
    with (
        patch.dict(sys.modules, {"__main__": fake_main}),
        patch.object(threading, "active_count", return_value=2),
    ):
        assert not _can_use_multiprocessing()
        assert _effective_workers(4, 5000) == 1
        assert _effective_workers(4, None) == 1

    # Multi-threaded (non-stdin) routes through ProcessPoolExecutor (forkserver) cleanly
    mols_big = [Molecule(i + 1, 1, "full", "+", "ACGTACGT" * 20, 0, 160) for i in range(280)]
    fq_mt = tmp_path / "mt.fq"
    tsv_mt = tmp_path / "mt.tsv.gz"
    with patch.object(threading, "active_count", return_value=2):
        n_mt = EmpiricalSequencer(model, workers=2).sequence_to_outputs(
            mols_big, fq_mt, tsv_mt, "u", 17
        )
    fq_1w = tmp_path / "1w.fq"
    n_1w = EmpiricalSequencer(model, workers=1).sequence_to_outputs(
        mols_big, fq_1w, tmp_path / "1w.tsv.gz", "u", 17
    )
    assert n_mt == n_1w == 280 and fq_mt.read_bytes() == fq_1w.read_bytes()

    # Unseeded run (seed=None) succeeds across >= 256 molecules with workers=2
    fq_none = tmp_path / "unseeded.fq"
    tsv_none = tmp_path / "unseeded.tsv.gz"
    n = EmpiricalSequencer(model, workers=2).sequence_to_outputs(
        mols_big, fq_none, tsv_none, "u", None
    )
    assert n == 280 and len(fq_none.read_text().splitlines()) == 280 * 4


class _CountingRandom(random.Random):
    """Random subclass counting per-method RNG draws deterministically."""

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.random_calls = 0
        self.gauss_calls = 0
        self.choice_calls = 0
        self.randbytes_calls = 0

    def random(self) -> float:
        self.random_calls += 1
        return super().random()

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        self.gauss_calls += 1
        return super().gauss(mu, sigma)

    def choice(self, seq: object) -> object:
        self.choice_calls += 1
        return super().choice(seq)  # type: ignore[arg-type]

    def randbytes(self, n: int) -> bytes:
        self.randbytes_calls += 1
        return super().randbytes(n)

    @property
    def total_calls(self) -> int:
        return self.random_calls + self.gauss_calls + self.choice_calls + self.randbytes_calls


def test_skip_blake2b_v2_fast_path_reduces_rng_operations() -> None:
    """skip_blake2b_v2 uses _quality_fast, _cached_prot, and far fewer RNG calls than per_base_v1."""
    profile = load_read_profile("ont_r10_sup_amplicon_v5")
    assert profile.errors is not None
    m1 = profile.errors.for_strand("+")
    m2 = replace(m1, rng_mode="skip_blake2b_v2")
    base = _realistic_muc1_seq()
    n_unique = 40
    n_reads = 400
    seqs = [
        base[: 100 + i % n_unique] + ("C" * (i % 4)) + base[100 + i % n_unique :]
        for i in range(n_reads)
    ]

    rng1 = _CountingRandom(11)
    for s in seqs:
        apply_errors(s, m1, rng1)

    _cached_prot.cache_clear()
    rng2 = _CountingRandom(11)
    for s in seqs:
        apply_errors(s, m2, rng2)
    cache_info = _cached_prot.cache_info()

    # Fast-path markers: _quality_fast uses 1 randbytes call per read instead of 64 gauss draws,
    # and _cached_prot caches the repeated template profiles.
    assert rng1.randbytes_calls == 0
    assert rng1.gauss_calls == n_reads * 65
    assert rng2.randbytes_calls == n_reads
    assert rng2.gauss_calls == n_reads
    assert cache_info.hits == n_reads - len(set(seqs))

    # Geometric skip-sampling draws O(errors) random() calls instead of O(exposed_bases).
    assert rng1.random_calls >= 10 * rng2.random_calls
    assert rng1.total_calls >= 10 * rng2.total_calls


def test_sequencer_for_resolves_threads_and_pipelines_wire_empirical(tmp_path: Path) -> None:
    p = tmp_path / "emp_pb.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "emp_pb",
                "platform": "pacbio",
                "calibration": "literature_parametric",
                "molecules": {
                    "forward_frac": 0.5,
                    "stutter": {"C7|+": {"-1": 0.1, "0": 0.9}},
                    "stutter_fallback": _FALLBACK,
                },
                "errors": {**_BASE_ERRORS, "rng_mode": "skip_blake2b_v2"},
            }
        )
    )
    cpu_cap = os.cpu_count() or 1
    pbsim = PbsimRun("pbsim", "samtools", "errhmm", "m.model", threads=4)
    seq_pb = sequencer_for(
        {"read_model": {"profile": str(p)}, "pacbio_params": {"threads": 2}}, pbsim
    )
    assert isinstance(seq_pb, EmpiricalSequencer) and seq_pb.workers == min(2, cpu_cap)

    seq_tools = sequencer_for({"read_model": {"profile": str(p)}, "tools": {"workers": 3}}, pbsim)
    assert isinstance(seq_tools, EmpiricalSequencer) and seq_tools.workers == min(3, cpu_cap)

    # Workers are capped by os.cpu_count() and adaptive batch sizing avoids oversubscription
    with patch("os.cpu_count", return_value=4):
        seq_capped = sequencer_for(
            {"read_model": {"profile": str(p)}, "pacbio_params": {"threads": 64}}, pbsim
        )
        assert isinstance(seq_capped, EmpiricalSequencer) and seq_capped.workers == 4
        assert _effective_workers(4, 100) == 1
        assert _effective_workers(4, 400) == 2
        assert _effective_workers(4, 6000) == 2
        assert _effective_workers(4, 12000) == 4
        assert _effective_workers(4, None) == 2

    # End-to-end PacBio empirical simulation without model_type/model_file in pacbio_params
    fwd = "GGAGAAAAGGAGACTTCGGCTACCCAG"
    rev = "GCCGTTGTGCACCAGAGTAGAAGCTGA"
    rev_rc = "TCAGCTTCTACTCTGGTGCACAACGGC"
    fa = tmp_path / "hap.fa"
    fa.write_text(f">hap1\n{'N' * 20}{fwd}{'ACGT' * 200}{rev_rc}{'N' * 20}\n")
    cfg_pb = {
        "amplicon_params": {"forward_primer": fwd, "reverse_primer": rev},
        "pacbio_params": {"coverage": 20, "threads": 2, "seed": 7},
        "read_simulation": {"output_dir": str(tmp_path / "pb_out")},
        "read_model": {"profile": str(p)},
    }
    out_fq = simulate_amplicon_reads_pipeline(cfg_pb, str(fa))
    assert Path(out_fq).exists() and len(Path(out_fq).read_text().splitlines()) == 20 * 4

    # ONT amplicon pipeline forwards threads into EmpiricalSequencer and matches 1-thread output
    p_ont = tmp_path / "emp_ont.json"
    p_ont.write_text(json.dumps({**json.loads(p.read_text()), "platform": "ont", "name": "eo"}))
    cfg_ont_1 = {
        "amplicon_params": {"forward_primer": fwd, "reverse_primer": rev},
        "ont_amplicon_params": {"coverage": 280, "threads": 1, "seed": 9},
        "read_simulation": {"output_dir": str(tmp_path / "ont_out_1")},
        "read_model": {"profile": str(p_ont)},
    }
    cfg_ont_2 = {
        **cfg_ont_1,
        "ont_amplicon_params": {"coverage": 280, "threads": 2, "seed": 9},
        "read_simulation": {"output_dir": str(tmp_path / "ont_out_2")},
    }
    out_ont_1 = simulate_ont_amplicon_pipeline(cfg_ont_1, str(fa))
    out_ont_2 = simulate_ont_amplicon_pipeline(cfg_ont_2, str(fa))
    assert Path(out_ont_1).exists() and len(Path(out_ont_1).read_text().splitlines()) == 280 * 4
    assert Path(out_ont_1).read_bytes() == Path(out_ont_2).read_bytes()


def test_amplicon_common_cycle_branching_triggers_vntr_unit_bounds(tmp_path: Path) -> None:
    """cycle_branching with pcr_slip_rate_per_cycle > 0 requests vntr_unit_bounds even if unit_stutter_rate == 0."""
    prep = AmpliconPrep(
        allele_templates=[],
        allele_coverages=[5],
        output_dir=tmp_path,
        output_base="cb",
        amplicon_sequences=["ACGT" * 20],
        haplotype_sequences=["ACGT" * 20],
    )
    model = SimpleNamespace(
        unit_stutter_rate=0.0,
        pcr_stutter_mode="cycle_branching",
        pcr_slip_rate_per_cycle=0.008,
        chimera_mode="fraction",
        chimera_rate=0.0,
        offtarget_frac=0.0,
        unit_stutter_skip_noncanonical=False,
    )
    run = PbsimRun("pbsim", "samtools", "qshmm", "m.model")
    with (
        patch(
            "muc_one_up.read_simulator.amplicon_common.vntr_unit_bounds", return_value=[[0, 60]]
        ) as vb,
        patch(
            "muc_one_up.read_simulator.amplicon_common.build_amplicon_molecules",
            return_value=[Molecule(1, 1, "full", "+", "ACGT", 0, 4)],
        ),
        patch("muc_one_up.read_simulator.amplicon_common.simulate_molecule_reads", return_value=1),
    ):
        n = simulate_truth_tracked_amplicons(
            prep,
            model,
            run,
            tmp_path,
            tmp_path / "o.fq",
            tmp_path / "t.tsv.gz",
            "cb",
            1,
            {},  # type: ignore[arg-type]
        )
    assert n == 1
    vb.assert_called_once()
