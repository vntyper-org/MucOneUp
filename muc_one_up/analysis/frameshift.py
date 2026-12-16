"""Exact Exon-2 MUC1-fs reading-frame translation and exploratory length metrics.

Translates the spliced Exon-2 coding sequence (``vntr_seq + right_flank[:324]``)
directly from codon frame 0 at the start of VNTR Repeat 1, stopping cleanly
before the Intron-2 splice donor (``GTGAGT`` at ``right_flank[324:330]``).

This avoids genomic ``orfipy`` intronic read-through and distinguishes all three
reading-frame regimes:
  - ``in_frame`` (``0 mod 3``): wild-type or benign in-frame indel (never MUC1-fs)
  - ``+1_mod3`` (``1 mod 3``): canonical MUC1-fs frame terminating at the Exon-2
    PTC (``TGA`` at ``right_flank[92:95]``) with the 31-aa neopeptide tail
    ``SFYSGAQRHLCQGYHNPSQQEHSILNSQPPL`` (unless truncated earlier by a premature
    stop codon such as Repeat 1 pos 45..47 or a downstream ``+1`` nonsense SNP)
  - ``+2_mod3`` (``2 mod 3``, equivalently ``-1``): non-MUC1-fs frameshift with
    no Exon-2 canonical PTC (``produces_muc1_fs = False``)

Note:
    MUC1-fs amino-acid length and allele repeat-count metrics derived from
    Ouahmane et al. (2026) and Vrbacká et al. (2025/2026) are labeled strictly
    as exploratory / research-use only and are never used as diagnostic clinical
    risk cutoffs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ..translate import dna_to_protein
from ..type_defs import RepeatUnit

EXON1_EXON2_5P_AA_SHORT = 34  # NM_001204285.2 / ENST00000620103.4 (58 + 44 = 102 bp)
EXON2_3P_LEN_BP = 324  # right_flank[:324], strictly before Intron 2 GTGAGT
EXON2_SPLICE_DONOR = "GTGAGT"
MUC1FS_PTC_OFFSET_BP = 92  # 0-based start of canonical TGA in right_flank
MUC1FS_TAIL_AA = "SFYSGAQRHLCQGYHNPSQQEHSILNSQPPL"  # 31 aa (junction + right[2:92])
MUC1FS_TAIL_CORE_AA = "FYSGAQRHLCQGYHNPSQQEHSILNSQPPL"  # 30 aa in right[2:92]
MUC1FS_MOTIF_16AA = "RCHLGPGHQAGPGLHR"
EXPLORATORY_PROGNOSIS_NOTE = (
    "Exploratory/research-use MUC1-fs metrics (Ouahmane et al. 2026; "
    "Vrbacka et al. 2025/2026); not validated for standalone clinical risk stratification."
)


def segment_vntr_unit_bounds(vntr_seq: str, repeat_seqs: set[str], unit_len: int = 60) -> list[int]:
    """Segment a VNTR DNA sequence into repeat-unit boundaries ``[0, ..., len(vntr_seq)]``.

    Uses an exact O(n) backward dynamic program over canonical repeat anchors
    maximizing ``(canonical_units, -gap_count, -total_gap_dev, terminal_ins_bonus)``
    subject to every non-canonical unit having length ``>= unit_len // 2``.
    This prevents out-of-phase canonical matches (such as shifted Repeat ``7``
    at offset +42 inside ``X+X`` / ``5+X`` / ``B+X``) from creating sub-unit
    fragments to steal phase, even across multi-mutation and multi-SNP VNTRs.
    """
    from bisect import bisect_left

    vntr = vntr_seq.upper()
    n = len(vntr)
    if n == 0:
        return [0]
    if unit_len <= 0 or n < unit_len or not repeat_seqs:
        return [0, n]

    half_unit = max(1, unit_len // 2)
    limit = n - unit_len
    canon_starts = [i for i in range(limit + 1) if vntr[i : i + unit_len] in repeat_seqs]
    if not canon_starts:
        return [0, n]
    canon_set = set(canon_starts)

    # Every boundary in an optimal segmentation is 0, n, a canonical start, or a canonical end.
    nodes_set = {0, n}
    for s in canon_starts:
        nodes_set.add(s)
        nodes_set.add(s + unit_len)
    nodes = sorted(nodes_set)

    # dp[pos] = (canon_units, -gap_count, -total_gap_dev, terminal_ins_bonus) from pos to n.
    # Unreachable tail nodes (0 < n - pos < half_unit) are absent from dp.
    dp: dict[int, tuple[int, int, int, int]] = {n: (0, 0, 0, 0)}
    choice: dict[int, int] = {}

    for pos in reversed(nodes[:-1]):
        best_score: tuple[int, int, int, int] | None = None
        best_next = -1

        if pos in canon_set:
            nxt = pos + unit_len
            if nxt in dp:
                c_units, c_gaps, c_dev, c_bonus = dp[nxt]
                cand = (c_units + 1, c_gaps, c_dev, c_bonus)
                if best_score is None or cand > best_score:
                    best_score = cand
                    best_next = nxt

        # Open a valid non-canonical unit [pos, j) with j - pos >= half_unit.
        # Terminal 3' insertions (e.g. X:dupA = X + "A") match a canonical repeat over
        # their first unit_len bp, breaking ties in favor of attributing the extra base
        # to the preceding unit rather than the following one.
        ins_bonus = 1 if pos in canon_set else 0
        idx = bisect_left(canon_starts, pos + half_unit)
        stop_pos: int | None = None
        while idx < len(canon_starts):
            j = canon_starts[idx]
            if stop_pos is not None and j >= stop_pos:
                break
            if j in dp and (j + unit_len) in dp:
                if stop_pos is None:
                    stop_pos = j + unit_len + half_unit
                gap_len = j - pos
                units_est = max(1, round(gap_len / unit_len))
                dev = abs(gap_len - units_est * unit_len)
                c_units, c_gaps, c_dev, c_bonus = dp[j]
                cand = (c_units, c_gaps - 1, c_dev - dev, c_bonus + ins_bonus)
                if best_score is None or cand > best_score:
                    best_score = cand
                    best_next = j
            idx += 1

        if n - pos >= half_unit and stop_pos is None:
            gap_len = n - pos
            units_est = max(1, round(gap_len / unit_len))
            dev = abs(gap_len - units_est * unit_len)
            cand = (0, -1, -dev, ins_bonus)
            if best_score is None or cand > best_score:
                best_score = cand
                best_next = n

        if best_score is not None:
            dp[pos] = best_score
            choice[pos] = best_next

    if 0 not in choice:
        return [0, n]

    bounds = [0]
    pos = 0
    while pos < n:
        pos = choice[pos]
        bounds.append(pos)
    return bounds


def _closest_canonical_repeat(mut_unit: str, repeats_dict: Mapping[str, str]) -> str:
    """Infer the closest canonical repeat to ``mut_unit`` by split-match + LCP/LCS."""
    best_key = (-1, -1, -1)
    best_seq = ""
    m_len = len(mut_unit)
    for sym in sorted(repeats_dict):
        cand = repeats_dict[sym].upper()
        c_len = len(cand)
        limit = min(m_len, c_len)
        lcp = 0
        while lcp < limit and mut_unit[lcp] == cand[lcp]:
            lcp += 1
        lcs = 0
        rem = limit - lcp
        while lcs < rem and mut_unit[m_len - 1 - lcs] == cand[c_len - 1 - lcs]:
            lcs += 1
        # Maximize total matching bases across a single indel split point k in [0..limit],
        # handling co-occurring SNPs + indels inside the same repeat unit.
        pfx_eq = [0] * (limit + 1)
        for k in range(limit):
            pfx_eq[k + 1] = pfx_eq[k] + (mut_unit[k] == cand[k])
        sfx_eq = 0
        best_split = pfx_eq[limit]
        for k in range(limit - 1, -1, -1):
            sfx_eq += mut_unit[m_len - (limit - k)] == cand[c_len - (limit - k)]
            total = pfx_eq[k] + sfx_eq
            if total > best_split:
                best_split = total
        score = (best_split, lcp + lcs, lcp)
        if score > best_key:
            best_key = score
            best_seq = cand
    return best_seq


def _count_motif_matches(
    seq: str, motif: str = MUC1FS_MOTIF_16AA, threshold: float = 0.8
) -> tuple[int, int | None]:
    """Return ``(match_count, first_match_index)`` for sliding-window motif hits."""
    m_len = len(motif)
    if len(seq) < m_len:
        return 0, None
    count = 0
    first_idx: int | None = None
    min_matches = int(threshold * m_len + 1e-9)
    if min_matches / m_len < threshold:
        min_matches += 1
    for i in range(len(seq) - m_len + 1):
        sub = seq[i : i + m_len]
        if sum(1 for a, b in zip(sub, motif, strict=True) if a == b) >= min_matches:
            if first_idx is None:
                first_idx = i
            count += 1
    return count, first_idx


def _resolve_frameshift_origin(
    vntr: str,
    repeat_chain: Sequence[RepeatUnit] | None,
    repeat_lengths: Sequence[int] | None,
    repeats_dict: Mapping[str, str] | None,
    mutated_repeat_index: int | None,
    prot_to_stop: str,
    produces_muc1_fs: bool,
    reading_frame_shift: str,
) -> tuple[int, int | None, int | None]:
    """Determine ``(total_vntr_units, frameshift_repeat_index, frameshift_start_aa)``."""
    unit_bounds: list[int] | None = None
    symbols: list[str] | None = None

    if repeat_chain is not None:
        symbols = [u.symbol for u in repeat_chain]
        total_units = len(symbols)
        if repeat_lengths is not None and len(repeat_lengths) == total_units:
            unit_bounds = [0]
            acc = 0
            for ln in repeat_lengths:
                acc += int(ln)
                unit_bounds.append(acc)
    elif repeats_dict:
        repeat_seqs = {s.upper() for s in repeats_dict.values()}
        unit_lens = {len(s) for s in repeat_seqs}
        if len(unit_lens) == 1:
            u_len = unit_lens.pop()
            unit_bounds = segment_vntr_unit_bounds(vntr, repeat_seqs, unit_len=u_len)
            seq_to_sym = {s.upper(): k for k, s in repeats_dict.items()}
            symbols = [
                seq_to_sym.get(vntr[unit_bounds[i] : unit_bounds[i + 1]], "")
                for i in range(len(unit_bounds) - 1)
            ]
            total_units = len(symbols)
        else:
            total_units = round(len(vntr) / 60) if len(vntr) >= 60 else (1 if vntr else 0)
    else:
        total_units = round(len(vntr) / 60) if len(vntr) >= 60 else (1 if vntr else 0)

    if reading_frame_shift == "in_frame":
        return total_units, None, None

    fs_rep_idx: int | None = mutated_repeat_index
    fs_bp_start: int | None = None
    fs_unit_len: int | None = None
    fs_symbol: str = ""

    # Derive the last transition from frame 0 into a non-zero frame when unit bounds are known.
    if unit_bounds is not None and len(unit_bounds) - 1 == total_units:
        if fs_rep_idx is not None and 1 <= fs_rep_idx <= total_units:
            fs_bp_start = unit_bounds[fs_rep_idx - 1]
            fs_unit_len = unit_bounds[fs_rep_idx] - fs_bp_start
            fs_symbol = symbols[fs_rep_idx - 1] if symbols else ""
        else:
            cum_frame = 0
            for idx in range(total_units):
                start_bp = unit_bounds[idx]
                u_len = unit_bounds[idx + 1] - start_bp
                next_frame = (cum_frame + u_len) % 3
                if cum_frame == 0 and next_frame != 0:
                    fs_rep_idx = idx + 1
                    fs_bp_start = start_bp
                    fs_unit_len = u_len
                    fs_symbol = symbols[idx] if symbols else ""
                cum_frame = next_frame
    elif fs_rep_idx is None and repeat_chain is not None:
        for idx, unit in enumerate(repeat_chain, start=1):
            if unit.mutated:
                fs_rep_idx = idx
                fs_symbol = unit.symbol
                break

    # Compute exact 0-based amino-acid index where the frameshifted sequence begins.
    fs_start_aa: int | None = None
    if fs_bp_start is not None and fs_unit_len is not None:
        base_aa = fs_bp_start // 3
        wt_unit = repeats_dict.get(fs_symbol, "").upper() if (repeats_dict and fs_symbol) else ""
        if not wt_unit and repeats_dict:
            wt_unit = _closest_canonical_repeat(
                vntr[fs_bp_start : fs_bp_start + fs_unit_len], repeats_dict
            )
        if wt_unit:
            wt_aa = dna_to_protein(wt_unit, include_stop=True)
            mut_slice_end = min(len(vntr), fs_bp_start + max(fs_unit_len, len(wt_unit)) + 2)
            mut_aa = dna_to_protein(vntr[fs_bp_start:mut_slice_end], include_stop=True)
            div = 0
            limit_aa = min(len(wt_aa), len(mut_aa), fs_unit_len // 3)
            while div < limit_aa and wt_aa[div] == mut_aa[div]:
                div += 1
            fs_start_aa = base_aa + div
        else:
            fs_start_aa = base_aa + (fs_unit_len // 3) if fs_unit_len > 60 else base_aa
    elif fs_rep_idx is not None:
        fs_start_aa = min(len(vntr) // 3, fs_rep_idx * 20)
    elif produces_muc1_fs:
        _, first_motif = _count_motif_matches(prot_to_stop)
        if first_motif is not None:
            # Canonical MUC1-fs motif RCHLG... starts at aa offset 2 of the 20-aa neo-repeat
            fs_start_aa = max(0, first_motif - 2)
            fs_rep_idx = max(1, min(total_units, (fs_start_aa // 20)))
        else:
            # Very late mutation (e.g. final repeat): only the post-VNTR tail is frameshifted
            fs_start_aa = len(vntr) // 3
            fs_rep_idx = total_units if total_units > 0 else None

    return total_units, fs_rep_idx, fs_start_aa


@dataclass(frozen=True)
class Exon2FrameshiftResult:
    """Deterministic Exon-2 MUC1-fs translation analysis for a single haplotype."""

    reading_frame_shift: str  # "in_frame", "+1_mod3", or "+2_mod3"
    produces_muc1_fs: bool
    ptc_in_exon2: bool
    ptc_offset_post_vntr_bp: int | None
    premature_stop_before_canonical_ptc: bool
    has_canonical_muc1_fs_tail: bool
    frameshift_repeat_index: int | None
    downstream_frameshifted_repeats: int
    total_vntr_units: int
    total_vntr_aa: int
    muc1_fs_vntr_aa: int
    post_vntr_fs_tail_aa: int
    muc1_fs_translated_aa: int
    total_mutant_protein_aa: int | None
    fs_peptide_tail: str
    muc1_fs_repeat_count: int
    exploratory_research_use_only: bool = True
    exploratory_note: str = EXPLORATORY_PROGNOSIS_NOTE

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


def analyze_exon2_frameshift(
    vntr_seq: str,
    right_flank: str,
    *,
    repeat_chain: Sequence[RepeatUnit] | None = None,
    repeat_lengths: Sequence[int] | None = None,
    repeats_dict: Mapping[str, str] | None = None,
    mutated_repeat_index: int | None = None,
) -> Exon2FrameshiftResult:
    """Analyze spliced Exon-2 translation (``vntr_seq + right_flank[:324]``) from frame 0.

    Args:
        vntr_seq: VNTR DNA sequence (from Repeat 1 start through Repeat 9 end).
        right_flank: Right flanking genomic DNA sequence starting immediately after Repeat 9.
        repeat_chain: Optional repeat unit chain for exact unit indexing.
        repeat_lengths: Optional per-repeat bp lengths matching ``repeat_chain``.
        repeats_dict: Optional canonical repeat dictionary for exact frameshift-start aa
            resolution and raw-FASTA unit segmentation.
        mutated_repeat_index: Optional explicit 1-based frameshift repeat index.

    Returns:
        Exon2FrameshiftResult with reading-frame classification, exact Exon-2 PTC
        coordinates, and exploratory MUC1-fs protein length metrics.
    """
    vntr = vntr_seq.upper()
    right = right_flank.upper()
    exon2_right = right[:EXON2_3P_LEN_BP]

    cds = vntr + exon2_right
    prot_full = dna_to_protein(cds, include_stop=True)
    stop_idx = prot_full.find("_")
    ptc_in_exon2 = stop_idx != -1
    prot_to_stop = prot_full[:stop_idx] if ptc_in_exon2 else prot_full
    ptc_offset_post_vntr_bp = (stop_idx * 3) - len(vntr) if ptc_in_exon2 else None

    rem = len(vntr) % 3
    if rem == 0:
        reading_frame_shift = "in_frame"
    elif rem == 1:
        reading_frame_shift = "+1_mod3"
    else:
        reading_frame_shift = "+2_mod3"

    premature_stop_before_canonical_ptc = (
        ptc_in_exon2
        and ptc_offset_post_vntr_bp is not None
        and ptc_offset_post_vntr_bp < MUC1FS_PTC_OFFSET_BP
    )
    has_canonical_muc1_fs_tail = (
        reading_frame_shift == "+1_mod3"
        and ptc_offset_post_vntr_bp == MUC1FS_PTC_OFFSET_BP
        and prot_to_stop.endswith(MUC1FS_TAIL_CORE_AA)
    )
    produces_muc1_fs = has_canonical_muc1_fs_tail

    total_vntr_units, fs_rep_idx, fs_start_aa = _resolve_frameshift_origin(
        vntr=vntr,
        repeat_chain=repeat_chain,
        repeat_lengths=repeat_lengths,
        repeats_dict=repeats_dict,
        mutated_repeat_index=mutated_repeat_index,
        prot_to_stop=prot_to_stop,
        produces_muc1_fs=produces_muc1_fs,
        reading_frame_shift=reading_frame_shift,
    )

    total_vntr_aa = len(vntr) // 3
    downstream_repeats = (
        max(0, total_vntr_units - fs_rep_idx)
        if (fs_rep_idx is not None and reading_frame_shift != "in_frame")
        else 0
    )

    if produces_muc1_fs and stop_idx != -1:
        start_aa = fs_start_aa if fs_start_aa is not None else total_vntr_aa
        muc1_fs_vntr_aa = max(0, total_vntr_aa - start_aa)
        post_vntr_fs_tail_aa = max(0, stop_idx - total_vntr_aa)
        muc1_fs_translated_aa = max(0, stop_idx - start_aa)
        total_mutant_protein_aa: int | None = EXON1_EXON2_5P_AA_SHORT + len(prot_to_stop)
        fs_peptide_tail = prot_to_stop[-len(MUC1FS_TAIL_AA) :]
        muc1_fs_repeat_count, _ = _count_motif_matches(prot_to_stop)
    else:
        muc1_fs_vntr_aa = 0
        post_vntr_fs_tail_aa = 0
        muc1_fs_translated_aa = 0
        total_mutant_protein_aa = None
        fs_peptide_tail = ""
        muc1_fs_repeat_count = 0

    return Exon2FrameshiftResult(
        reading_frame_shift=reading_frame_shift,
        produces_muc1_fs=produces_muc1_fs,
        ptc_in_exon2=ptc_in_exon2,
        ptc_offset_post_vntr_bp=ptc_offset_post_vntr_bp,
        premature_stop_before_canonical_ptc=premature_stop_before_canonical_ptc,
        has_canonical_muc1_fs_tail=has_canonical_muc1_fs_tail,
        frameshift_repeat_index=fs_rep_idx,
        downstream_frameshifted_repeats=downstream_repeats,
        total_vntr_units=total_vntr_units,
        total_vntr_aa=total_vntr_aa,
        muc1_fs_vntr_aa=muc1_fs_vntr_aa,
        post_vntr_fs_tail_aa=post_vntr_fs_tail_aa,
        muc1_fs_translated_aa=muc1_fs_translated_aa,
        total_mutant_protein_aa=total_mutant_protein_aa,
        fs_peptide_tail=fs_peptide_tail,
        muc1_fs_repeat_count=muc1_fs_repeat_count,
    )


def summarize_diploid_frameshift(
    hap_results: Sequence[Exon2FrameshiftResult],
    record_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-haplotype Exon-2 MUC1-fs results into a sample-level summary.

    Emits the shared cross-repo exploratory MUC1-fs schema including
    ``wt_allele_repeats`` and ``mut_allele_repeats`` for heterozygous carriers.
    """
    fs_haps = [h for h in hap_results if h.produces_muc1_fs]
    shifted_haps = [h for h in hap_results if h.reading_frame_shift != "in_frame"]
    wt_haps = [h for h in hap_results if h.reading_frame_shift == "in_frame"]

    if fs_haps:
        primary = fs_haps[0]
        mut_allele_repeats: int | None = primary.total_vntr_units
    elif shifted_haps:
        primary = shifted_haps[0]
        mut_allele_repeats = primary.total_vntr_units
    elif hap_results:
        primary = hap_results[0]
        mut_allele_repeats = None
    else:
        primary = None
        mut_allele_repeats = None

    wt_allele_repeats: int | None = wt_haps[0].total_vntr_units if wt_haps else None

    hap_dicts: list[dict[str, Any]] = []
    for idx, res in enumerate(hap_results):
        entry = res.to_dict()
        entry["haplotype_index"] = idx + 1
        if record_ids is not None and idx < len(record_ids):
            entry["record_id"] = record_ids[idx]
        hap_dicts.append(entry)

    return {
        "produces_muc1_fs": bool(fs_haps),
        "reading_frame_shift": primary.reading_frame_shift if primary else "in_frame",
        "frameshift_repeat_index": primary.frameshift_repeat_index if primary else None,
        "downstream_frameshifted_repeats": primary.downstream_frameshifted_repeats
        if primary
        else 0,
        "muc1_fs_vntr_aa": primary.muc1_fs_vntr_aa if primary else 0,
        "muc1_fs_translated_aa": primary.muc1_fs_translated_aa if primary else 0,
        "post_vntr_fs_tail_aa": primary.post_vntr_fs_tail_aa if primary else 0,
        "total_vntr_aa": primary.total_vntr_aa if primary else 0,
        "wt_allele_repeats": wt_allele_repeats,
        "mut_allele_repeats": mut_allele_repeats,
        "ptc_in_exon2": primary.ptc_in_exon2 if primary else False,
        "ptc_offset_post_vntr_bp": primary.ptc_offset_post_vntr_bp if primary else None,
        "premature_stop_before_canonical_ptc": (
            primary.premature_stop_before_canonical_ptc if primary else False
        ),
        "exploratory_research_use_only": True,
        "exploratory_note": EXPLORATORY_PROGNOSIS_NOTE,
        "haplotypes": hap_dicts,
    }
