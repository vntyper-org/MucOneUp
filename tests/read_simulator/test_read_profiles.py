"""Tests for read profiles: loading, validation, config overlay and built-ins."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from muc_one_up.read_simulator.read_profiles import (
    active_read_profile,
    apply_read_profile,
    list_builtin_profiles,
    load_read_profile,
)

MINIMAL = {
    "schema_version": 1,
    "name": "test_ont",
    "platform": "ont",
    "calibration": "generic",
    "description": "unit-test profile",
    "provenance": {"source": "unit test"},
    "config_overrides": {
        "ont_amplicon_params": {"accuracy_mean": 0.985, "difference_ratio": "33:31:36"},
        "amplicon_params": {"pcr_bias": {"preset": "madritsch2025_r10"}},
    },
    "molecules": {"forward_frac": 0.5, "stutter": {"C7|+": {"-1": 0.3, "0": 0.7}}},
    "fragments": {"length_median": 5000, "length_sigma": 0.45},
}


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    return path


def test_load_from_path_parses_all_parts(tmp_path: Path) -> None:
    profile = load_read_profile(str(_write(tmp_path, MINIMAL)))
    assert profile.name == "test_ont" and profile.platform == "ont"
    assert profile.molecules.forward_frac == 0.5
    assert profile.fragments.length_median == 5000
    assert len(profile.sha256) == 64


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"schema_version": 2}, "schema_version"),
        ({"platform": "illumina"}, "platform"),
        ({"surprise": 1}, "unknown"),
        ({"config_overrides": {"tools": {"pbsim3": "x"}}}, "config_overrides"),
        ({"molecules": {"forward_frac": 2}}, "forward_frac"),
    ],
)
def test_invalid_profiles_rejected(tmp_path: Path, mutation: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_read_profile(str(_write(tmp_path, {**MINIMAL, **mutation})))


def test_unknown_name_lists_builtins() -> None:
    with pytest.raises(ValueError, match="Available"):
        load_read_profile("no_such_profile")


def test_apply_overlays_config_and_marks_active(tmp_path: Path) -> None:
    path = _write(tmp_path, MINIMAL)
    config = {
        "ont_amplicon_params": {"model_file": "m.model", "accuracy_mean": 0.95},
        "amplicon_params": {"forward_primer": "ACGT", "reverse_primer": "TTGG"},
    }
    merged = apply_read_profile(config, load_read_profile(str(path)))
    assert merged["ont_amplicon_params"] == {
        "model_file": "m.model",
        "accuracy_mean": 0.985,
        "difference_ratio": "33:31:36",
    }
    assert merged["amplicon_params"]["pcr_bias"] == {"preset": "madritsch2025_r10"}
    assert merged["amplicon_params"]["forward_primer"] == "ACGT"
    assert config["ont_amplicon_params"]["accuracy_mean"] == 0.95  # input not mutated
    assert active_read_profile(merged).name == "test_ont"
    assert active_read_profile(config) is None


def test_active_profile_rejects_profile_edited_after_apply(tmp_path: Path) -> None:
    """A profile edited during a batch was used silently (#128)."""
    path = _write(tmp_path, MINIMAL)
    merged = apply_read_profile({}, load_read_profile(str(path)))
    _write(tmp_path, {**MINIMAL, "description": "edited"})
    with pytest.raises(ValueError, match="changed on disk"):
        active_read_profile(merged)


def test_api_simulate_reads_applies_profile_like_cli(tmp_path: Path) -> None:
    """A read_model in an API config skipped config_overrides and the platform check (#128)."""
    from muc_one_up.read_simulation import simulate_reads

    path = str(_write(tmp_path, MINIMAL))
    config = {"read_simulation": {"simulator": "amplicon"}, "read_model": {"profile": path}}
    with pytest.raises(ValueError, match="platform 'ont', not 'pacbio'"):
        simulate_reads(config, "in.fa")

    captured: dict = {}
    config["read_simulation"] = {"simulator": "ont-amplicon", "skip_alignment": True}
    with patch(
        "muc_one_up.read_simulator.ont_amplicon_pipeline.simulate_ont_amplicon_pipeline",
        side_effect=lambda cfg, *a, **k: captured.setdefault("config", cfg),
    ):
        simulate_reads(config, "in.fa")
    assert captured["config"]["ont_amplicon_params"]["accuracy_mean"] == 0.985
    assert captured["config"]["read_model"]["sha256"] == load_read_profile(path).sha256


def test_apply_rejects_overlay_that_breaks_section_schema(tmp_path: Path) -> None:
    bad = {**MINIMAL, "config_overrides": {"ont_amplicon_params": {"accuracy_mean": 3}}}
    with pytest.raises(ValueError, match="ont_amplicon_params"):
        apply_read_profile({}, load_read_profile(str(_write(tmp_path, bad))))


@pytest.mark.parametrize("name", list_builtin_profiles())
def test_builtin_profiles_load(name: str) -> None:
    profile = load_read_profile(name)
    assert profile.name == name
    assert profile.provenance.get("source")


def test_config_schema_accepts_read_model_section() -> None:
    from jsonschema import validate

    from muc_one_up.config import CONFIG_SCHEMA

    validate(instance={"profile": "x"}, schema=CONFIG_SCHEMA["properties"]["read_model"])


def test_ont_amplicon_params_reject_accuracy_sd():
    """pbsim3 has no --accuracy-sd, so the key must not validate (#115)."""
    import jsonschema

    from muc_one_up.config import CONFIG_SCHEMA

    schema = CONFIG_SCHEMA["properties"]["ont_amplicon_params"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"accuracy_sd": 0.01}, {**schema, "required": []})


def test_profile_fragments_beat_config_file(tmp_path: Path) -> None:
    """config < profile: config-file fragment lengths yield to the profile (#114)."""
    from muc_one_up.read_simulator.ont_fragment_pipeline import _fragment_settings

    config = {"ont_fragment_params": {"length_median": 1000, "length_sigma": 0.9, "n_reads": 7}}
    merged = apply_read_profile(config, load_read_profile(str(_write(tmp_path, MINIMAL))))
    assert merged["ont_fragment_params"] == {
        "length_median": 5000,
        "length_sigma": 0.45,
        "n_reads": 7,
    }
    _, fragments, _ = _fragment_settings(merged)
    assert (fragments.length_median, fragments.length_sigma) == (5000, 0.45)


def test_cli_fragment_flags_still_beat_profile(tmp_path: Path) -> None:
    from muc_one_up.read_simulator.ont_fragment_pipeline import _fragment_settings

    merged = apply_read_profile({}, load_read_profile(str(_write(tmp_path, MINIMAL))))
    merged["ont_fragment_params"]["length_median"] = 800  # what reads ont --read-length-median does
    _, fragments, _ = _fragment_settings(merged)
    assert (fragments.length_median, fragments.length_sigma) == (800, 0.45)


def test_profile_without_fragments_keeps_config_lengths(tmp_path: Path) -> None:
    data = {k: v for k, v in MINIMAL.items() if k != "fragments"}
    config = {"ont_fragment_params": {"length_median": 1000}}
    merged = apply_read_profile(config, load_read_profile(str(_write(tmp_path, data))))
    assert merged["ont_fragment_params"] == {"length_median": 1000}


def test_profile_pcr_preset_drops_config_preset_parameters(tmp_path: Path) -> None:
    """A config alpha/e_max must not silently override the profile's preset (#114)."""
    config = {
        "amplicon_params": {
            "forward_primer": "ACGT",
            "reverse_primer": "TTGG",
            "pcr_bias": {"preset": "default", "alpha": 0.5, "e_max": 0.7, "stochastic": True},
        }
    }
    merged = apply_read_profile(config, load_read_profile(str(_write(tmp_path, MINIMAL))))
    assert merged["amplicon_params"]["pcr_bias"] == {
        "preset": "madritsch2025_r10",
        "stochastic": True,
    }


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"name": None}, "name"),
        ({"fragments": {"median": 5}}, "fragments"),
        ({"errors": {"mismatch_rate": 0.01}}, "errors"),
        ({"molecules": {"forward_frac": "0.5"}}, "molecules"),
        ({"molecules": {"stutter": {"C7|+": {"-8": 1.0}}}}, "C7"),
    ],
)
def test_malformed_profiles_raise_value_error(tmp_path: Path, mutation: dict, match: str) -> None:
    """Construction errors must surface as ValueError naming the problem (#124)."""
    data = {**MINIMAL, **mutation}
    data = {k: v for k, v in data.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        load_read_profile(str(_write(tmp_path, data)))


ERRORS = {
    "mismatch_rate": 0.008,
    "insertion_rate": 0.005,
    "deletion_rate": 0.004,
    "insertion_len_pmf": {"1": 1.0},
    "deletion_len_pmf": {"1": 1.0},
}
FALLBACK = {
    "rule": "log_odds_interpolate",
    "log_odds_slope_per_base": 0.5,
    "max_extrapolation_bases": 4,
    "generic": {"ref_len": 3, "pmf": {"-1": 0.05, "0": 0.95}},
}


@pytest.mark.parametrize(
    "molecules",
    [
        {"forward_frac": 0.5},
        {"forward_frac": 0.5, "stutter": {"C7|+": {"-1": 0.3, "0": 0.7}}},
    ],
)
def test_empirical_errors_require_stutter_fallback(tmp_path: Path, molecules: dict) -> None:
    """Protected runs without stutter would be error-free by construction (#132)."""
    data = {**MINIMAL, "molecules": molecules, "errors": ERRORS}
    with pytest.raises(ValueError, match="stutter_fallback") as info:
        load_read_profile(str(_write(tmp_path, data)))
    assert "helpers/calibrate_read_profile.py" in str(info.value)
    assert "Homopolymer stutter coverage" in str(info.value)


def test_empirical_errors_with_stutter_fallback_load(tmp_path: Path) -> None:
    molecules = {**MINIMAL["molecules"], "stutter_fallback": FALLBACK}
    data = {**MINIMAL, "molecules": molecules, "errors": ERRORS}
    profile = load_read_profile(str(_write(tmp_path, data)))
    assert profile.molecules.stutter is not None
    assert profile.molecules.stutter.resolve("A", 5, "-") is not None


def test_protected_runs_shorter_than_stutter_min_len_rejected(tmp_path: Path) -> None:
    molecules = {**MINIMAL["molecules"], "stutter_fallback": FALLBACK}
    errors = {**ERRORS, "hp_min_len": 2}
    data = {**MINIMAL, "molecules": molecules, "errors": errors}
    with pytest.raises(ValueError, match="hp_min_len"):
        load_read_profile(str(_write(tmp_path, data)))


ONT_PROFILES = [
    *(f"ont_r10_sup_amplicon_v{v}" for v in (1, 2, 3, 4, 5)),
    *(f"ont_r10_genomic_v{v}" for v in (1, 2, 3)),
]


@pytest.mark.parametrize("name", ONT_PROFILES)
def test_ont_profiles_record_stutter_fit_provenance(name: str) -> None:
    profile = load_read_profile(name)
    fit = profile.provenance["stutter_fit"]
    assert fit["min_target_n"] >= 1
    assert set(fit["fitted_keys"]) == set(profile.molecules.stutter.pmfs)
    assert "rule" in fit and "generic" in fit


@pytest.mark.parametrize("kind", ["sup_amplicon", "genomic"])
def test_v2_profiles_add_only_strand_rates_to_v1(kind: str) -> None:
    """v2 refits per-strand rates (#131); v1 stays unchanged so its outputs reproduce."""
    v1, v2 = (load_read_profile(f"ont_r10_{kind}_{v}") for v in ("v1", "v2"))
    assert v1.errors is not None and v2.errors is not None
    assert v1.errors.strand_rates is None and set(v2.errors.strand_rates or {}) == {"+", "-"}
    assert v2.errors.for_strand("+") != v2.errors.for_strand("-")
    assert replace(v2.errors, strand_rates=None) == v1.errors
    assert v2.molecules == v1.molecules and v2.fragments == v1.fragments
    assert v2.config_overrides == v1.config_overrides


def test_v3_amplicon_profile_adds_only_unit_stutter_to_v2() -> None:
    """v3 adds fitted whole-unit PCR stutter (#131); v2 stays unchanged so its outputs reproduce."""
    v2, v3 = (load_read_profile(f"ont_r10_sup_amplicon_{v}") for v in ("v2", "v3"))
    assert v3.name == "ont_r10_sup_amplicon_v3"
    assert 0 < v3.molecules.unit_stutter_rate < 0.01
    assert {k for k, _ in v3.molecules.unit_stutter_pmf} == {-2, -1, 1}
    assert replace(v3.molecules, unit_stutter_rate=0.0, unit_stutter_pmf=()) == v2.molecules
    assert v3.errors == v2.errors and v3.fragments == v2.fragments
    assert v3.config_overrides == v2.config_overrides
    assert v3.provenance["unit_stutter_fit"]["n_alleles"] == 18


def test_v4_amplicon_profile_refits_only_strand_rates_and_unit_stutter() -> None:
    """v4 refits strand rates and unit stutter (#131); everything else is v3."""
    v3, v4 = (load_read_profile(f"ont_r10_sup_amplicon_{v}") for v in ("v3", "v4"))
    assert v4.name == "ont_r10_sup_amplicon_v4"
    assert v3.errors is not None and v4.errors is not None
    assert v4.errors.strand_rates != v3.errors.strand_rates
    assert replace(v4.errors, strand_rates=None) == replace(v3.errors, strand_rates=None)
    assert 0 < v4.molecules.unit_stutter_rate < v3.molecules.unit_stutter_rate
    no_slip = {"unit_stutter_rate": 0.0, "unit_stutter_pmf": ()}
    assert replace(v4.molecules, **no_slip) == replace(v3.molecules, **no_slip)
    assert v4.fragments == v3.fragments and v4.config_overrides == v3.config_overrides
    assert v4.provenance["unit_stutter_fit"]["refit"]["template_vntr_units"] == 73


def test_v5_amplicon_profile_enables_issue_131_realism_fixes() -> None:
    """v5 refits smear/chimera/concatemer rates and enables unit-boundary & anchor protection."""
    v4, v5 = (load_read_profile(f"ont_r10_sup_amplicon_{v}") for v in ("v4", "v5"))
    assert v5.name == "ont_r10_sup_amplicon_v5"
    assert v5.errors == v4.errors
    assert v5.fragments == v4.fragments and v5.config_overrides == v4.config_overrides
    assert v5.molecules.chimera_mode == "unit_boundary"
    assert v5.molecules.unit_stutter_interior_margin == 1
    assert v5.molecules.unit_stutter_skip_noncanonical is True
    assert v5.molecules.smear_rate < v4.molecules.smear_rate
    assert v5.molecules.concatemer_rate < v4.molecules.concatemer_rate
    assert v5.molecules.stutter == v4.molecules.stutter
    assert v5.molecules.unit_stutter_rate == v4.molecules.unit_stutter_rate
    assert v5.molecules.unit_stutter_pmf == v4.molecules.unit_stutter_pmf
    # Legacy v4 retains default fields so seeded outputs stay byte-identical.
    assert v4.molecules.chimera_mode == "fraction"
    assert v4.molecules.unit_stutter_interior_margin == 0
    assert v4.molecules.unit_stutter_skip_noncanonical is False


def test_v3_genomic_profile_refits_only_strand_rates_on_real_c7_template() -> None:
    """genomic_v3 refits strand_rates on a real-like ~0.626 C7/60bp template (#131)."""
    v2, v3 = (load_read_profile(f"ont_r10_genomic_{v}") for v in ("v2", "v3"))
    assert v3.name == "ont_r10_genomic_v3"
    assert v2.errors is not None and v3.errors is not None
    assert v3.errors.strand_rates != v2.errors.strand_rates
    assert replace(v3.errors, strand_rates=None) == replace(v2.errors, strand_rates=None)
    assert v3.molecules == v2.molecules and v3.fragments == v2.fragments
    assert v3.config_overrides == v2.config_overrides
    # Higher real-like C7 density lowers the residual '+' non-HP deletion rate vs v2.
    assert v3.errors.for_strand("+").deletion_rate < v2.errors.for_strand("+").deletion_rate
    c7_density = v3.provenance["calibration_report"]["strand_fit"]["runs_per_60bp"]["C7"][0]
    assert c7_density >= 0.60


@pytest.mark.parametrize(
    ("name", "sha256"),
    [
        (
            "ont_r10_sup_amplicon_v1",
            "e5374a78e40cad8aa824dd35c1b93db2793b443c72f1b5e9522d733cfbe7b243",
        ),
        (
            "ont_r10_sup_amplicon_v2",
            "856c4ed0858035dcee9617f646b906482ca50bded395ffd1bfbc62288c1ef80f",
        ),
        (
            "ont_r10_sup_amplicon_v3",
            "15b5949cd9c544a799c29a21a1475192ee7308d98fed972742d9220371710a3e",
        ),
        (
            "ont_r10_sup_amplicon_v4",
            "fe0a809c166a80d90605fd6b69861f6db3f35aa38967c4b1862a318da2f3396b",
        ),
        ("ont_r10_genomic_v1", "5d2965cced8103997f8836808ffc2408108790be4d7742ad68dba6c9c74aff77"),
        ("ont_r10_genomic_v2", "ed5aa7249b8a713784391df7d20c54c37fea1f92ab3cbcce501c512fe2da009a"),
    ],
)
def test_released_profiles_are_byte_identical(name: str, sha256: str) -> None:
    """Released profiles never change, so runs made with them reproduce."""
    assert load_read_profile(name).sha256 == sha256


def test_amplicon_profile_fits_dupc_c8_on_both_strands() -> None:
    table = load_read_profile("ont_r10_sup_amplicon_v1").molecules.stutter
    assert {"C8|+", "C8|-"} <= set(table.pmfs)


@pytest.mark.parametrize("key", ["C3|+", "G4|both"])
def test_error_free_fitted_entry_for_protected_run_rejected(tmp_path: Path, key: str) -> None:
    """A fitted P(0) = 1 would make a protected run error-free (#132 review)."""
    stutter = {**MINIMAL["molecules"]["stutter"], key: {"0": 1.0}}
    molecules = {**MINIMAL["molecules"], "stutter": stutter, "stutter_fallback": FALLBACK}
    data = {**MINIMAL, "molecules": molecules, "errors": ERRORS}
    with pytest.raises(ValueError, match=re.escape(key)):
        load_read_profile(str(_write(tmp_path, data)))


def test_genomic_profile_interpolates_c5_c6_between_fitted_c4_and_c7() -> None:
    """WGS target lacks C5/C6 (n < 300): they lie between fitted C4 and C7 (#132 review)."""
    table = load_read_profile("ont_r10_genomic_v1").molecules.stutter
    assert table.fallback is not None and table.fallback.rule == "log_odds_interpolate"
    for strand in "+-":
        p0 = [dict(table.resolve("C", n, strand)).get(0, 0.0) for n in (4, 5, 6, 7)]
        assert p0[0] > p0[1] > p0[2] > p0[3], strand


def test_v5_and_genomic_v3_end_to_end_with_mosaic_weights(tmp_path: Path) -> None:
    """Smoke-test ont_r10_sup_amplicon_v5 and ont_r10_genomic_v3 end-to-end with 3-hap mosaic."""
    import gzip

    from muc_one_up.read_simulator.ont_amplicon_pipeline import simulate_ont_amplicon_pipeline
    from muc_one_up.read_simulator.ont_fragment_pipeline import simulate_ont_fragment_pipeline
    from muc_one_up.read_simulator.output_config import OutputConfig
    from muc_one_up.read_simulator.read_profiles import resolve_read_model
    from muc_one_up.simulate import simulate_diploid

    repo_cfg = json.loads((Path(__file__).resolve().parents[2] / "config.json").read_text())
    haps = simulate_diploid(repo_cfg, num_haplotypes=3, fixed_lengths=[30, 40, 35], seed=7)
    fa = tmp_path / "mosaic3.fa"
    fa.write_text("".join(f">hap{i}\n{h.sequence}\n" for i, h in enumerate(haps, 1)))

    # Amplicon v5 with 3-haplotype mosaic allele_weights
    amp_cfg = resolve_read_model(repo_cfg, "ont-amplicon", "ont_r10_sup_amplicon_v5")
    amp_cfg["ont_amplicon_params"]["coverage"] = 120
    amp_cfg["ont_amplicon_params"]["seed"] = 19
    amp_cfg["amplicon_params"]["allele_weights"] = [0.5, 0.35, 0.15]
    amp_fq = simulate_ont_amplicon_pipeline(
        amp_cfg, str(fa), output_config=OutputConfig(out_dir=tmp_path / "amp", out_base="m3")
    )
    assert Path(amp_fq).exists()
    with gzip.open(tmp_path / "amp" / "m3_read_truth.tsv.gz", "rt") as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh][1:]
    ontarget = [r for r in rows if r[3] != "offtarget"]
    assert len(ontarget) == 120
    assert {r[1] for r in ontarget} == {"1", "2", "3"}

    # Genomic v3 with 3-haplotype mosaic allele_weights
    frag_cfg = resolve_read_model(repo_cfg, "ont-fragments", "ont_r10_genomic_v3")
    frag_cfg["ont_fragment_params"]["n_reads"] = 120
    frag_cfg["ont_fragment_params"]["seed"] = 23
    frag_cfg["ont_fragment_params"]["allele_weights"] = [0.5, 0.35, 0.15]
    frag_fq = simulate_ont_fragment_pipeline(
        frag_cfg, str(fa), output_config=OutputConfig(out_dir=tmp_path / "frag", out_base="g3")
    )
    assert Path(frag_fq).exists()
    with gzip.open(tmp_path / "frag" / "g3_read_truth.tsv.gz", "rt") as fh:
        frows = [line.rstrip("\n").split("\t") for line in fh][1:]
    assert len(frows) == 120
    assert {r[1] for r in frows} == {"1", "2", "3"}


def test_builtin_profiles_include_wave1_pcr_profiles() -> None:
    builtins = set(list_builtin_profiles())
    assert {
        "ont_r10_sup_amplicon_v6",
        "hifi_revio_amplicon_v2",
        "ont_r10_duplex_amplicon_v1",
    } <= builtins


@pytest.mark.parametrize(
    ("name", "expected_platform", "expected_calibration", "max_total_rate"),
    [
        ("ont_r10_sup_amplicon_v6", "ont", "measured", 0.025),
        ("hifi_revio_amplicon_v2", "pacbio", "literature_parametric", 0.001),
        ("ont_r10_duplex_amplicon_v1", "ont", "literature_parametric", 0.002),
    ],
)
def test_wave1_pcr_profiles_validate_contract(
    tmp_path: Path,
    name: str,
    expected_platform: str,
    expected_calibration: str,
    max_total_rate: float,
) -> None:
    from muc_one_up.read_simulator.read_profiles import BUILTIN_DIR

    raw = json.loads((BUILTIN_DIR / f"{name}.json").read_text())
    assert raw["schema_version"] == 1
    assert raw["name"] == name
    assert raw["platform"] == expected_platform
    assert raw["calibration"] == expected_calibration
    assert raw["errors"]["rng_mode"] == "skip_blake2b_v2"
    assert raw["molecules"]["pcr_stutter_mode"] == "cycle_branching"
    assert raw["molecules"]["pcr_cycles"] >= 1
    assert 0.0 < raw["molecules"]["pcr_cycle_efficiency"] <= 1.0
    assert raw["molecules"]["pcr_initial_templates"] >= 1
    assert 0.0 < raw["molecules"]["pcr_slip_rate_per_cycle"] <= 1.0

    profile = load_read_profile(name)
    assert profile.molecules.stutter is not None
    assert profile.molecules.stutter.fallback is not None
    assert profile.molecules.pcr_stutter_mode == "cycle_branching"
    assert profile.errors is not None
    assert profile.errors.rng_mode == "skip_blake2b_v2"
    assert profile.errors.total_rate <= max_total_rate

    repo_cfg = json.loads((Path(__file__).resolve().parents[2] / "config.json").read_text())
    merged = apply_read_profile(repo_cfg, profile)
    assert merged["read_model"]["name"] == name


def test_wave1_profile_biological_targets_and_simulation() -> None:
    import random

    from muc_one_up.read_simulator.molecules import (
        MoleculeModel,
        SourceInterval,
        build_amplicon_molecules,
    )
    from muc_one_up.read_simulator.read_profiles import BUILTIN_DIR

    v5 = load_read_profile("ont_r10_sup_amplicon_v5")
    v6_raw = json.loads((BUILTIN_DIR / "ont_r10_sup_amplicon_v6.json").read_text())
    v6_mols = MoleculeModel.from_dict(v6_raw["molecules"])
    assert v6_mols.stutter == v5.molecules.stutter
    assert v6_mols.unit_stutter_pmf == v5.molecules.unit_stutter_pmf
    assert v6_mols.pcr_stutter_mode == "cycle_branching"

    revio_raw = json.loads((BUILTIN_DIR / "hifi_revio_amplicon_v2.json").read_text())
    revio_mols = MoleculeModel.from_dict(revio_raw["molecules"])
    assert revio_mols.stutter is not None
    for strand in "+-":
        c7_pmf = dict(revio_mols.stutter.resolve("C", 7, strand) or ())
        c7_del = sum(p for d, p in c7_pmf.items() if d < 0)
        assert c7_del < 0.005

    duplex_raw = json.loads((BUILTIN_DIR / "ont_r10_duplex_amplicon_v1.json").read_text())
    duplex_mols = MoleculeModel.from_dict(duplex_raw["molecules"])
    assert duplex_mols.stutter is not None
    c7_dels = [
        sum(p for d, p in dict(duplex_mols.stutter.resolve("C", 7, st) or ()).items() if d < 0)
        for st in "+-"
    ]
    assert sum(c7_dels) / 2 == pytest.approx(0.015, abs=0.003)

    unit = "GCCCACGGTGTCACCTCGGCCCCGGACACCAGGCCGGCCCCGGGCTCCACCGCCCCCCCA"
    amp = "TTTTT" + (unit * 30) + "GGGGG"
    bounds = list(range(5, 5 + 30 * 60 + 1, 60))
    flank = [SourceInterval(1, 0, "ACGT" * 500)]
    for mol_model in (v6_mols, revio_mols, duplex_mols):
        mols = build_amplicon_molecules(
            [amp],
            [200],
            mol_model,
            random.Random(31),
            offtarget_sources=flank,
            unit_bounds=[bounds],
        )
        assert sum(m.kind != "offtarget" for m in mols) == 200
        assert any(m.detail.startswith("unit_stutter:") for m in mols)
