"""Cross-repo MUC1 repeat & mutation dictionary parity tests.

Mode 1 (always runs in CI): verifies the pinned canonical SHA-256 digest and
biological/bijection/reading-frame invariants of ``config.json`` against the
reconciled MucOneUp <-> MucOneSpan contract.

Mode 2 (runs when a sibling ``MucOneSpan`` checkout exists): performs a live
structural diff against ``MucOneSpan/src/muc_one_span/data/repeats/repeats.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from muc_one_up.mutate import apply_mutations
from muc_one_up.translate import dna_to_protein
from muc_one_up.type_defs import HaplotypeResult, MutationTarget, RepeatUnit

CANONICAL_DICTIONARY_SHA256 = "dbaef73f44cef583b8281953a8ce03d3075c00ccfc5bf13cc412136c5c86a9da"

EXON2_3P_LEN_BP = 324
MUC1FS_PTC_OFFSET_BP = 92
MUC1FS_TAIL_AA = "SFYSGAQRHLCQGYHNPSQQEHSILNSQPPL"
MUC1FS_CANONICAL_X_AA = "SPRCHLGPGHQAGPGLHRPP"

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.json"


def build_shared_payload(
    repeats: dict[str, str],
    flanking_hg38: dict[str, str],
    mutations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build the canonical cross-repo parity payload (identical across both repos)."""

    def _norm_change(ch: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": ch["type"],
            "start": int(ch["start"]),
            "end": int(ch["end"]) if "end" in ch else None,
        }
        if ch.get("sequence"):
            out["sequence"] = str(ch["sequence"])
        return out

    shared_muts = {
        name: {
            "type": m.get("type", "real"),
            "allowed_repeats": sorted(m["allowed_repeats"]),
            "changes": [_norm_change(c) for c in m["changes"]],
        }
        for name, m in sorted(mutations.items())
        if m.get("type", "real") != "synthetic"
    }
    return {
        "schema_version": 1,
        "repeats": dict(sorted(repeats.items())),
        "flanking_hg38": {
            "left": flanking_hg38["left"],
            "right": flanking_hg38["right"],
            "vntr_region": flanking_hg38["vntr_region"],
        },
        "exon2_frame_contract": {
            "vntr_start_frame": 0,
            "exon2_3p_length_bp": EXON2_3P_LEN_BP,
            "muc1fs_ptc_offset_post_vntr_bp": MUC1FS_PTC_OFFSET_BP,
            "muc1fs_ptc_codon": "TGA",
            "muc1fs_post_vntr_tail_aa": MUC1FS_TAIL_AA,
            "muc1fs_canonical_x_repeat_aa": MUC1FS_CANONICAL_X_AA,
        },
        "mutations": shared_muts,
    }


def _load_local_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _local_payload() -> dict[str, Any]:
    cfg = _load_local_config()
    return build_shared_payload(
        repeats=cfg["repeats"],
        flanking_hg38=cfg["constants"]["hg38"],
        mutations=cfg["mutations"],
    )


def _apply_one_mutation(cfg: dict[str, Any], mut_name: str, repeat_id: str) -> str:
    repeat_seq = cfg["repeats"][repeat_id]
    mini_cfg = {
        "repeats": cfg["repeats"],
        "constants": {"hg38": {"left": "", "right": ""}},
        "mutations": cfg["mutations"],
    }
    results = [HaplotypeResult(sequence=repeat_seq, chain=[RepeatUnit(repeat_id)])]
    mutated_results, _ = apply_mutations(
        config=mini_cfg,
        results=results,
        mutation_name=mut_name,
        targets=[MutationTarget(1, 1)],
    )
    return mutated_results[0].sequence


def test_canonical_dictionary_sha256_matches_pinned_digest() -> None:
    """Any uncoordinated edit to shared repeats, hg38 flanks, or mutations fails CI."""
    payload = _local_payload()
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(serialized).hexdigest()
    assert digest == CANONICAL_DICTIONARY_SHA256, (
        "Shared MUC1 dictionary SHA-256 drifted from canonical parity digest. "
        "Coordinate changes in both MucOneUp/config.json and "
        "MucOneSpan/src/muc_one_span/data/repeats/repeats.json before updating "
        f"CANONICAL_DICTIONARY_SHA256 (got {digest})."
    )


def test_repeat_dictionary_invariants() -> None:
    """All 36 repeats are unique 60-bp ACGT strings matching Vrbacká 2025."""
    repeats = _load_local_config()["repeats"]
    assert len(repeats) == 36
    assert len(set(repeats.values())) == 36
    for name, seq in repeats.items():
        assert len(seq) == 60, f"Repeat {name} length {len(seq)} != 60"
        assert set(seq) <= {"A", "C", "G", "T"}, f"Non-ACGT base in repeat {name}"

    assert repeats["L"] == "GCCCACGGTGTCACCTCAGCCCCGGACACCAGGCCGGCCCCGGGCTCCGCCGCCGCCCCA"
    assert repeats["R"] == "GCCCACGGTGTCACCTCGGCCACGGACACCAGGCCGGCCCCGGGCTCCACCGCCCCCCCA"
    assert repeats["S"] == "GCCCACGGTGTCACCTCGGCCCCGGAGAGCAGGCCGGCCCCGGGCTCCACCGCCCCCGCA"
    assert repeats["aH"] == "GCCCACGGTGTCACCTCGGCCCCGGAGAGCAGGCCGGCCCCGGGCTCCACCGCCTCCCCA"
    assert repeats["bJ"] == "GCCCACGGTGTCACCTCGGCCCCGGACACCAGGCCCGCCCCGGGCTCCACCGCCCCCGCA"


def test_shared_mutation_templates_are_bijective_and_frame_consistent() -> None:
    """57 unique shared templates, 0 collisions, and exact Exon-2 reading frames."""
    cfg = _load_local_config()
    repeats = cfg["repeats"]
    right_exon2 = cfg["constants"]["hg38"]["right"][:EXON2_3P_LEN_BP]
    wt_repeat_seqs = set(repeats.values())

    shared_muts = {
        name: m for name, m in cfg["mutations"].items() if m.get("type", "real") != "synthetic"
    }
    assert len(shared_muts) == 16
    assert "insG_pos58" not in cfg["mutations"]

    expected_dupc_repeats = {
        k for k, s in repeats.items() if s[51] == "G" and s[52:59] == "CCCCCCC" and s[59] != "C"
    }
    assert len(expected_dupc_repeats) == 12
    assert set(shared_muts["dupC"]["allowed_repeats"]) == expected_dupc_repeats

    seen_templates: dict[str, tuple[str, str]] = {}
    for mut_name, mut_def in shared_muts.items():
        mut_type = mut_def.get("type", "real")
        assert mut_type in {"real", "benign_inframe"}
        for rep_id in mut_def["allowed_repeats"]:
            mut_seq = _apply_one_mutation(cfg, mut_name, rep_id)
            assert mut_seq not in wt_repeat_seqs, (
                f"{rep_id}:{mut_name} collided with an unmutated repeat"
            )
            assert mut_seq not in seen_templates, (
                f"Template collision between {seen_templates[mut_seq]} and {(rep_id, mut_name)}"
            )
            seen_templates[mut_seq] = (rep_id, mut_name)

            delta = len(mut_seq) - len(repeats[rep_id])
            vntr = (
                repeats["X"]
                + mut_seq
                + repeats["X"]
                + repeats["X"]
                + repeats["6"]
                + repeats["7"]
                + repeats["8"]
                + repeats["9"]
            )
            prot = dna_to_protein(vntr + right_exon2, include_stop=True)
            if mut_type == "real":
                assert delta % 3 == 1, f"{rep_id}:{mut_name} delta={delta} is not +1 mod 3"
                stop_idx = prot.find("_")
                assert stop_idx != -1, f"{rep_id}:{mut_name} missing Exon-2 PTC"
                ptc_offset = stop_idx * 3 - len(vntr)
                assert ptc_offset == MUC1FS_PTC_OFFSET_BP, (
                    f"{rep_id}:{mut_name} PTC offset {ptc_offset} != {MUC1FS_PTC_OFFSET_BP}"
                )
                assert prot[:stop_idx].endswith(MUC1FS_TAIL_AA)
            else:
                assert delta % 3 == 0, f"{rep_id}:{mut_name} benign delta={delta} != 0 mod 3"
                assert "_" not in prot, f"{rep_id}:{mut_name} introduced an Exon-2 stop codon"

    assert len(seen_templates) == 57


def test_exon2_flank_boundary_invariants() -> None:
    """Verify GRCh38/hg19 Exon-1/Exon-2 splice boundaries and canonical PTC site."""
    constants = _load_local_config()["constants"]
    for asm in ("hg38", "hg19"):
        left = constants[asm]["left"]
        right = constants[asm]["right"]
        assert len(left) == 10000
        assert len(right) == 10000
        assert left[9396:9399] == "ATG"
        assert (len(left[9396:9454]) + len(left[-44:])) % 3 == 0
        assert (len(left[9396:9454]) + len(left[-71:])) % 3 == 0
        assert left[-46:-44] == "AG"
        assert left[-73:-71] == "AG"
        assert right[:EXON2_3P_LEN_BP].endswith("GAAATG")
        assert right[EXON2_3P_LEN_BP : EXON2_3P_LEN_BP + 6] == "GTGAGT"
        assert right[MUC1FS_PTC_OFFSET_BP : MUC1FS_PTC_OFFSET_BP + 3] == "TGA"


def test_live_sibling_muconespan_dictionary_parity() -> None:
    """Mode 2: live diff against MucOneSpan/repeats.json when checked out locally."""
    env_path = os.environ.get("MUCONESPAN_REPO")
    sibling_root = Path(env_path) if env_path else REPO_ROOT.parent / "MucOneSpan"
    sibling_dict = sibling_root / "src" / "muc_one_span" / "data" / "repeats" / "repeats.json"
    if not sibling_dict.exists():
        pytest.skip(
            "sibling MucOneSpan repo not checked out; standalone canonical SHA-256 verified"
        )

    sibling_data = json.loads(sibling_dict.read_text(encoding="utf-8"))
    sibling_payload = build_shared_payload(
        repeats=sibling_data["repeats"],
        flanking_hg38=sibling_data["flanking_hg38"],
        mutations=sibling_data["mutations"],
    )
    local_payload = _local_payload()
    assert local_payload == sibling_payload
