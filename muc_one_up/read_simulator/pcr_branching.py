"""PCR product artefacts, whole-unit stutter, and Galton-Watson cycle-branching simulation.

Extracted from :mod:`.molecules` to keep molecule models lean while supporting
both legacy independent per-molecule unit slippage (``"independent"``) and
clonal Galton-Watson cycle-branching PCR amplification (``"cycle_branching"``).

All functions are pure and deterministic under the injected :class:`random.Random`.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from .stutter import Pmf, StutterTable

if TYPE_CHECKING:
    from .molecules import MoleculeModel

_EditT = TypeVar("_EditT")
_ACGT = frozenset("ACGT")

SMEAR_MAX_KEEP = 0.95  # smear products keep at most this fraction of the amplicon
CHIMERA_MODES = ("fraction", "unit_boundary")
PCR_STUTTER_MODES = ("independent", "cycle_branching")

_MIN_POOL_CAP = 4096
_MAX_POOL_CAP = 32768
_DEFAULT_BRANCHING_PMF: Pmf = ((-1, 0.9), (1, 0.1))

RunTuple = tuple[tuple[int, int, str], ...]
_EntrySpec = tuple[float, tuple[int, ...], tuple[float, ...]]
_FastBucketItem = tuple[int, int, str, int, tuple[int, ...], tuple[float, ...]]
_FastHighItem = tuple[int, int, str, int, float, tuple[int, ...], tuple[float, ...]]
_FastBucket = tuple[int, float, tuple[_FastBucketItem, ...]]
FastPlan = tuple[tuple[_FastHighItem, ...], tuple[_FastBucket, ...]]

__all__ = [
    "CHIMERA_MODES",
    "PCR_STUTTER_MODES",
    "SMEAR_MAX_KEEP",
    "BranchingEvent",
    "FastPlan",
    "FastStutterSession",
    "PcrBranchingSample",
    "PcrLineage",
    "apply_compiled_stutter",
    "apply_stutter_uncached",
    "canonical_unit_flags",
    "chimera_product",
    "choose_pcr_product",
    "compile_stutter_plan",
    "iter_offtarget_specs",
    "join_homopolymer_runs",
    "resolve_amplicon_slot",
    "runs_for_pcr_product",
    "sample_pcr_branching",
    "select_chimera_partner",
    "slice_homopolymer_runs",
    "smear_product",
    "unit_stutter",
    "validate_pcr_model_fields",
]


def select_chimera_partner(
    idx: int,
    amplicons: Sequence[str],
    counts: Sequence[int],
    unit_bounds: Sequence[Sequence[int]],
    rng: random.Random,
) -> tuple[
    str | None,
    Sequence[int] | None,
    Callable[[], tuple[str | None, Sequence[int] | None]] | None,
]:
    """Select fixed partner (diploid) or weighted picker (multi-haplotype) for chimeras."""
    n_haps = len(amplicons)
    if n_haps == 2:
        other = 1 - idx
        if counts[other] > 0:
            return amplicons[other], (unit_bounds[other] if unit_bounds else None), None
    elif n_haps > 2:
        other_indices = [j for j in range(n_haps) if j != idx and counts[j] > 0]
        if other_indices:
            other_weights = [counts[j] for j in other_indices]

            def _pick() -> tuple[str | None, Sequence[int] | None]:
                chosen = rng.choices(other_indices, weights=other_weights)[0]
                return amplicons[chosen], (unit_bounds[chosen] if unit_bounds else None)

            return None, None, _pick
    return None, None, None


def smear_product(
    seq: str,
    smear_junction_beta: tuple[float, float],
    smear_min_keep: float,
    rng: random.Random,
) -> tuple[str, str]:
    """Generate a single-junction truncated PCR smear product."""
    a, b = smear_junction_beta
    start = int(rng.betavariate(a, b) * len(seq))
    keep = rng.uniform(smear_min_keep, SMEAR_MAX_KEEP)
    min_bases = max(1, math.ceil(smear_min_keep * len(seq)))
    deleted = min(round((1.0 - keep) * len(seq)), len(seq) - min_bases)
    resume = min(len(seq), start + max(0, deleted))
    return seq[:start] + seq[resume:], f"deletion:{start}-{resume}"


def chimera_product(
    first: str,
    second: str,
    rng: random.Random,
    *,
    mode: str = "fraction",
    bounds_first: Sequence[int] | None = None,
    bounds_second: Sequence[int] | None = None,
) -> tuple[str, str]:
    """Join two haplotype amplicons at a homologous fraction or repeat-unit boundary."""
    frac = rng.uniform(0.1, 0.9)
    if (
        mode == "unit_boundary"
        and bounds_first is not None
        and bounds_second is not None
        and len(bounds_first) >= 3
        and len(bounds_second) >= 3
    ):
        idx_a = max(1, min(len(bounds_first) - 2, round(frac * (len(bounds_first) - 1))))
        idx_b = max(1, min(len(bounds_second) - 2, round(frac * (len(bounds_second) - 1))))
        cut_a, cut_b = bounds_first[idx_a], bounds_second[idx_b]
    else:
        cut_a, cut_b = int(frac * len(first)), int(frac * len(second))
    return first[:cut_a] + second[cut_b:], f"junction:{cut_a}|{cut_b}"


def choose_pcr_product(
    amplicon: str,
    partner: str | None,
    *,
    smear_rate: float,
    smear_junction_beta: tuple[float, float],
    smear_min_keep: float,
    chimera_rate: float,
    chimera_mode: str,
    concatemer_rate: float,
    rng: random.Random,
    bounds_self: Sequence[int] | None = None,
    bounds_partner: Sequence[int] | None = None,
    partner_picker: Callable[[], tuple[str | None, Sequence[int] | None]] | None = None,
) -> tuple[str, str, str]:
    """Pick the PCR product kind for one molecule slot; returns ``(kind, seq, detail)``."""
    draw = rng.random()
    if draw < smear_rate:
        seq, detail = smear_product(amplicon, smear_junction_beta, smear_min_keep, rng)
        return "smear", seq, detail
    draw -= smear_rate
    if draw < chimera_rate:
        if partner_picker is not None:
            partner, bounds_partner = partner_picker()
        if partner is None:  # chimeras need two haplotypes; the slot stays full-length
            return "full", amplicon, ""
        seq, detail = chimera_product(
            amplicon,
            partner,
            rng,
            mode=chimera_mode,
            bounds_first=bounds_self,
            bounds_second=bounds_partner,
        )
        return "chimera", seq, detail
    draw -= chimera_rate
    if draw < concatemer_rate:
        return "concatemer", amplicon + amplicon, ""
    return "full", amplicon, ""


def canonical_unit_flags(
    seq: str, bounds: Sequence[int], canonical_repeats: Collection[str] | None
) -> tuple[bool, ...]:
    """Return one boolean per unit indicating whether it matches a canonical repeat."""
    n_units = len(bounds) - 1
    if n_units <= 0:
        return ()
    if canonical_repeats is not None:
        return tuple(
            seq[bounds[u] : bounds[u + 1]].upper() in canonical_repeats for u in range(n_units)
        )
    lengths = [bounds[u + 1] - bounds[u] for u in range(n_units)]
    modal_len = max(sorted(set(lengths)), key=lengths.count)
    return tuple(length == modal_len for length in lengths)


def unit_stutter(
    seq: str,
    bounds: Sequence[int],
    unit_stutter_rate: float,
    unit_stutter_pmf: Pmf,
    rng: random.Random,
    *,
    interior_margin: int = 0,
    skip_noncanonical: bool = False,
    canonical_flags: Sequence[bool] | None = None,
) -> tuple[str, str] | None:
    """Delete or duplicate k whole VNTR units independently for one molecule."""
    n_units = len(bounds) - 1
    if rng.random() >= unit_stutter_rate * n_units:
        return None
    units, weights = zip(*unit_stutter_pmf, strict=True)
    k = rng.choices(units, weights=weights)[0]
    abs_k = abs(k)
    if abs_k >= n_units:  # keep at least one unit
        return None
    if interior_margin == 0 and not skip_noncanonical:
        i = rng.randrange(n_units - abs_k + 1)
    else:
        lo, hi = interior_margin, n_units - abs_k - interior_margin
        if lo > hi:
            return None
        if skip_noncanonical:
            flags = (
                canonical_flags
                if canonical_flags is not None
                else canonical_unit_flags(seq, bounds, None)
            )
            candidates = [idx for idx in range(lo, hi + 1) if all(flags[idx : idx + abs_k])]
            if not candidates:
                return None
            i = rng.choice(candidates)
        else:
            i = rng.randrange(lo, hi + 1)
    a, b = bounds[i], bounds[i + abs_k]
    seq = seq[:a] + seq[b:] if k < 0 else seq[:b] + seq[a:b] + seq[b:]
    return seq, f"unit_stutter:{k:+d}:{a}-{b}"


@dataclass(frozen=True, slots=True)
class BranchingEvent:
    """One clonal PCR slippage event recorded during cycle branching."""

    k: int
    start: int
    end: int
    unit_count: int
    bp_len: int


@dataclass(frozen=True, slots=True)
class PcrLineage:
    """Clonal VNTR unit lineage propagated across PCR cycles."""

    units: tuple[int, ...]
    flags: tuple[bool, ...]
    events: tuple[BranchingEvent, ...]


class PcrBranchingSample:
    """Subsampled clonal PCR lineages with lazy sequence materialization."""

    def __init__(
        self,
        amplicon: str,
        bounds: Sequence[int],
        lineages: list[PcrLineage],
        sampled_lids: list[int],
    ) -> None:
        self._amplicon = amplicon
        self._bounds = bounds
        self._lineages = lineages
        self._sampled_lids = sampled_lids
        self._prefix = amplicon[: bounds[0]] if bounds else amplicon
        self._suffix = amplicon[bounds[-1] :] if bounds else ""
        self._unit_seqs = (
            [amplicon[bounds[u] : bounds[u + 1]] for u in range(len(bounds) - 1)]
            if len(bounds) >= 2
            else []
        )
        self._cache: dict[int, tuple[str, str]] = {0: (amplicon, "")}

    def __len__(self) -> int:
        return len(self._sampled_lids)

    def get_with_id(self, slot_idx: int) -> tuple[int, str, str]:
        """Return ``(lineage_id, seq, detail)`` for ``slot_idx``."""
        lid = self._sampled_lids[slot_idx]
        cached = self._cache.get(lid)
        if cached is not None:
            return lid, cached[0], cached[1]
        lineage = self._lineages[lid]
        if not lineage.events:
            res = (self._amplicon, "")
        else:
            seq = self._prefix + "".join(self._unit_seqs[u] for u in lineage.units) + self._suffix
            detail = ",".join(f"unit_stutter:{e.k:+d}:{e.start}-{e.end}" for e in lineage.events)
            res = (seq, detail)
        self._cache[lid] = res
        return lid, res[0], res[1]

    def get(self, slot_idx: int) -> tuple[str, str]:
        """Return ``(seq, detail)`` for ``slot_idx``; wild-type returns ``(amplicon, "")``."""
        _, seq, detail = self.get_with_id(slot_idx)
        return seq, detail


def _draw_binomial(n: int, p: float, rng: random.Random) -> int:
    """Exact Binomial(n, p) deviate using only ``rng.random()`` in O(min(n, np)) time."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if p > 0.5:
        return n - _draw_binomial(n, 1.0 - p, rng)
    rand = rng.random
    if n <= 32 or p < 1e-15:
        return sum(1 for _ in range(n) if rand() < p)
    log1mp = math.log1p(-p)
    if log1mp == 0.0:
        return 0
    inv_log1mp = 1.0 / log1mp
    if not math.isfinite(inv_log1mp):
        return 0
    k = 0
    idx = -1
    while True:
        u = rand()
        if u >= 1.0 - 1e-15:
            u = 1.0 - 1e-15
        step_f = math.log1p(-u) * inv_log1mp
        if not math.isfinite(step_f):
            break
        idx += 1 + math.floor(step_f)
        if idx >= n:
            break
        k += 1
    return k


def _draw_hypergeometric(n_pop: int, m_cat: int, k_draw: int, rng: random.Random) -> int:
    """Exact Hypergeometric(n_pop, m_cat, k_draw) deviate using only ``rng.random()``."""
    if m_cat <= 0 or k_draw <= 0:
        return 0
    if k_draw >= n_pop:
        return m_cat
    marked = 0
    rem_pop = n_pop
    rem_k = k_draw
    rand = rng.random
    for _ in range(m_cat):
        if rem_k <= 0:
            break
        if rand() * rem_pop < rem_k:
            marked += 1
            rem_k -= 1
        rem_pop -= 1
    return marked


def _downsample_counts(
    pool_counts: dict[int, int], total: int, keep: int, rng: random.Random
) -> dict[int, int]:
    """Subsample ``keep`` molecules without replacement from clonal ``pool_counts``."""
    if keep >= total:
        return dict(pool_counts)
    if keep <= 0:
        return {}
    # Place largest clone (typically WT) last so it receives rem_keep with zero RNG draws.
    items = sorted(pool_counts.items(), key=lambda kv: (kv[1], kv[0]))
    out: dict[int, int] = {}
    rem_total = total
    rem_keep = keep
    for lid, cnt in items[:-1]:
        if rem_keep <= 0:
            break
        kept = _draw_hypergeometric(rem_total, cnt, rem_keep, rng)
        rem_total -= cnt
        rem_keep -= kept
        if kept > 0:
            out[lid] = kept
    last_lid, _ = items[-1]
    if rem_keep > 0:
        out[last_lid] = rem_keep
    return out


def _mutate_lineage(
    parent: PcrLineage,
    bounds: Sequence[int],
    units_choices: tuple[int, ...],
    weights: tuple[float, ...],
    margin: int,
    skip_noncanonical: bool,
    rng: random.Random,
) -> PcrLineage | None:
    """Apply one interior whole-unit slippage event to ``parent`` or return None if impossible."""
    k = rng.choices(units_choices, weights=weights)[0]
    abs_k = abs(k)
    curr_n = len(parent.units)
    if abs_k >= curr_n:
        return None
    lo, hi = margin, curr_n - abs_k - margin
    if lo > hi:
        return None
    if skip_noncanonical:
        candidates = [idx for idx in range(lo, hi + 1) if all(parent.flags[idx : idx + abs_k])]
        if not candidates:
            return None
        i = rng.choice(candidates)
    else:
        i = rng.randrange(lo, hi + 1)
    selected = parent.units[i : i + abs_k]
    a = bounds[min(selected)]
    b = bounds[max(selected) + 1]
    bp_len = sum(bounds[u + 1] - bounds[u] for u in selected)
    event = BranchingEvent(k=k, start=a, end=b, unit_count=abs_k, bp_len=bp_len)
    if k < 0:
        new_units = parent.units[:i] + parent.units[i + abs_k :]
        new_flags = parent.flags[:i] + parent.flags[i + abs_k :]
    else:
        new_units = (
            parent.units[: i + abs_k] + parent.units[i : i + abs_k] + parent.units[i + abs_k :]
        )
        new_flags = (
            parent.flags[: i + abs_k] + parent.flags[i : i + abs_k] + parent.flags[i + abs_k :]
        )
    return PcrLineage(new_units, new_flags, (*parent.events, event))


def sample_pcr_branching(
    amplicon: str,
    bounds: Sequence[int],
    count: int,
    *,
    pcr_cycles: int,
    pcr_cycle_efficiency: float,
    pcr_initial_templates: int,
    pcr_slip_rate_per_cycle: float,
    unit_stutter_pmf: Pmf,
    interior_margin: int,
    skip_noncanonical: bool,
    rng: random.Random,
    canonical_flags: Sequence[bool] | None = None,
) -> PcrBranchingSample:
    """Simulate Galton-Watson PCR amplification and subsample ``count`` template lineages.

    Memory and CPU stay bounded in ``O(pcr_cycles * pool_cap)`` via clone-count
    tracking and exact hypergeometric pool capping once pool size exceeds ``pool_cap``.
    Outer flanking repeat units (at least 1 on each end) are always preserved.
    """
    n_units = len(bounds) - 1
    flags = (
        tuple(canonical_flags)
        if canonical_flags is not None
        else (
            canonical_unit_flags(amplicon, bounds, None)
            if skip_noncanonical and n_units > 0
            else (True,) * max(0, n_units)
        )
    )
    wt_lineage = PcrLineage(tuple(range(max(0, n_units))), flags, ())
    lineages: list[PcrLineage] = [wt_lineage]
    if count <= 0:
        return PcrBranchingSample(amplicon, bounds, lineages, [])

    effective_margin = max(1, interior_margin)
    pmf = unit_stutter_pmf if unit_stutter_pmf else _DEFAULT_BRANCHING_PMF
    units_choices, weights = zip(*pmf, strict=True)
    min_abs_k = min(abs(k) for k, p in pmf if p > 0)
    if pcr_slip_rate_per_cycle <= 0.0 or n_units < 2 * effective_margin + min_abs_k:
        return PcrBranchingSample(amplicon, bounds, lineages, [0] * count)

    pool_cap = min(_MAX_POOL_CAP, max(_MIN_POOL_CAP, count * 2, pcr_initial_templates))
    total = min(pcr_initial_templates, pool_cap)
    pool_counts: dict[int, int] = {0: total}
    lineage_index: dict[PcrLineage, int] = {wt_lineage: 0}

    for _ in range(pcr_cycles):
        next_counts: dict[int, int] = dict(pool_counts)
        total_next = total
        for lid, cnt in pool_counts.items():
            n_copies = _draw_binomial(cnt, pcr_cycle_efficiency, rng)
            if n_copies <= 0:
                continue
            n_slips = _draw_binomial(n_copies, pcr_slip_rate_per_cycle, rng)
            kept_same = n_copies - n_slips
            if kept_same > 0:
                next_counts[lid] = next_counts.get(lid, 0) + kept_same
                total_next += kept_same
            if n_slips > 0:
                parent = lineages[lid]
                for _ in range(n_slips):
                    child = _mutate_lineage(
                        parent,
                        bounds,
                        units_choices,
                        weights,
                        effective_margin,
                        skip_noncanonical,
                        rng,
                    )
                    if child is None:
                        next_counts[lid] = next_counts.get(lid, 0) + 1
                    else:
                        child_id = lineage_index.get(child)
                        if child_id is None:
                            child_id = len(lineages)
                            lineages.append(child)
                            lineage_index[child] = child_id
                        next_counts[child_id] = next_counts.get(child_id, 0) + 1
                    total_next += 1
        if total_next > pool_cap:
            pool_counts = _downsample_counts(next_counts, total_next, pool_cap, rng)
            total = pool_cap
        else:
            pool_counts = next_counts
            total = total_next

    if count <= total:
        expanded: list[int] = []
        for lid in sorted(pool_counts):
            expanded.extend([lid] * pool_counts[lid])
        sampled_lids = rng.sample(expanded, count)
    else:
        lids = sorted(pool_counts)
        lid_weights = [pool_counts[lid] for lid in lids]
        sampled_lids = rng.choices(lids, weights=lid_weights, k=count)
    return PcrBranchingSample(amplicon, bounds, lineages, sampled_lids)


def join_homopolymer_runs(
    seq: str,
    runs_left: RunTuple,
    cut_left: int,
    runs_right: RunTuple,
    cut_right: int,
    min_len: int,
) -> RunTuple:
    """Compute exact homopolymer runs of ``seq = left[:cut_left] + right[cut_right:]``."""
    n_seq = len(seq)
    if n_seq == 0:
        return ()
    eff = max(min_len, 1)
    ch_l = seq[cut_left - 1].upper() if cut_left > 0 else ""
    ch_r = seq[cut_left].upper() if cut_left < n_seq else ""
    acgt = _ACGT
    jl = cut_left
    if ch_l in acgt:
        jl -= 1
        while jl > 0 and seq[jl - 1].upper() == ch_l:
            jl -= 1
    jr = cut_left
    if ch_r in acgt:
        jr += 1
        while jr < n_seq and seq[jr].upper() == ch_r:
            jr += 1
    mid: list[tuple[int, int, str]] = []
    if ch_l in acgt and ch_l == ch_r:
        if jr - jl >= eff:
            mid.append((jl, jr, ch_l))
    else:
        if ch_l in acgt and cut_left - jl >= eff:
            mid.append((jl, cut_left, ch_l))
        if ch_r in acgt and jr - cut_left >= eff:
            mid.append((cut_left, jr, ch_r))

    out: list[tuple[int, int, str]] = []
    for rs, re_, base in runs_left:
        if re_ > jl:
            break
        out.append((rs, re_, base))
    out.extend(mid)
    shift = cut_left - cut_right
    min_rs = jr - shift
    for rs, re_, base in runs_right:
        if rs >= min_rs:
            out.append((rs + shift, re_ + shift, base))
    return tuple(out)


def slice_homopolymer_runs(
    runs: RunTuple,
    run_ends: Sequence[int],
    start: int,
    length: int,
    min_len: int,
) -> RunTuple:
    """Compute exact homopolymer runs of ``source[start : start + length]`` via ``bisect``."""
    if not runs or length <= 0:
        return ()
    eff = max(min_len, 1)
    end_off = start + length
    idx = bisect_right(run_ends, start)
    n_runs = len(runs)
    out: list[tuple[int, int, str]] = []
    while idx < n_runs:
        rs, re_, base = runs[idx]
        if rs >= end_off:
            break
        cs = rs if rs > start else start
        ce = re_ if re_ < end_off else end_off
        if ce - cs >= eff:
            out.append((cs - start, ce - start, base))
        idx += 1
    return tuple(out)


def _resolve_error_entry(
    table: StutterTable,
    base: str,
    run_len: int,
    strand: str,
    strand_cache: dict[tuple[str, int], _EntrySpec],
) -> _EntrySpec:
    entry = strand_cache.get((base, run_len))
    if entry is not None:
        return entry
    pmf = table.resolve(base, run_len, strand)
    if not pmf:
        entry = (0.0, (), ())
    else:
        errs = sorted(((d, p) for d, p in pmf if d != 0 and p > 0), key=lambda dp: (-dp[1], dp[0]))
        p_err = sum(p for _, p in errs)
        if p_err <= 0.0:
            entry = (0.0, (), ())
        else:
            deltas = tuple(d for d, _ in errs)
            acc = 0.0
            cums = (*((acc := acc + p / p_err) for _, p in errs[:-1]), 1.0)
            entry = (p_err, deltas, cums)
    strand_cache[(base, run_len)] = entry
    return entry


def _pick_delta(deltas: tuple[int, ...], cums: tuple[float, ...], u: float) -> int:
    if len(deltas) == 1:
        return deltas[0]
    for idx in range(len(cums)):
        if u < cums[idx]:
            return deltas[idx]
    return deltas[-1]


def _apply_hits(
    seq: str,
    hits: list[tuple[int, int, str, int, int]],
    edit_factory: Callable[[int, str, int, int], _EditT],
) -> tuple[str, tuple[_EditT, ...]]:
    if not hits:
        return seq, ()
    if len(hits) > 1:
        hits.sort()
    parts: list[str] = []
    edits: list[_EditT] = []
    p_app = parts.append
    e_app = edits.append
    last = 0
    for start, end, base, run_len, delta in hits:
        new_len = run_len + delta
        if last < start:
            p_app(seq[last:start])
        run = seq[start:end]
        p_app(run[:new_len] if delta < 0 else run + run[-1] * delta)
        e_app(edit_factory(start, base, run_len, new_len))
        last = end
    if last < len(seq):
        p_app(seq[last:])
    return "".join(parts), tuple(edits)


def compile_stutter_plan(
    runs: RunTuple,
    table: StutterTable,
    strand: str,
    strand_cache: dict[tuple[str, int], _EntrySpec],
) -> FastPlan:
    """Compile a template's homopolymer runs into bucketed fast-skip stutter plans."""
    buckets: dict[float, list[_FastBucketItem]] = {}
    high: list[_FastHighItem] = []
    for start, end, base in runs:
        run_len = end - start
        p_err, deltas, cums = _resolve_error_entry(table, base, run_len, strand, strand_cache)
        if p_err <= 0.0:
            continue
        if p_err > 0.25:
            high.append((start, end, base, run_len, p_err, deltas, cums))
        else:
            buckets.setdefault(p_err, []).append((start, end, base, run_len, deltas, cums))
    compiled_buckets: list[_FastBucket] = []
    for p_err, items in buckets.items():
        if p_err < 1e-15:
            for item in items:
                high.append((item[0], item[1], item[2], item[3], p_err, item[4], item[5]))
            continue
        log_q = math.log1p(-p_err)
        if log_q == 0.0:
            continue
        inv_log_q = 1.0 / log_q
        if not math.isfinite(inv_log_q):
            continue
        compiled_buckets.append((len(items), inv_log_q, tuple(items)))
    return tuple(high), tuple(compiled_buckets)


def apply_compiled_stutter(
    seq: str,
    compiled: FastPlan,
    rng: random.Random,
    edit_factory: Callable[[int, str, int, int], _EditT],
) -> tuple[str, tuple[_EditT, ...]]:
    """Apply homopolymer stutter using a precompiled template plan and geometric skips."""
    high, buckets = compiled
    rand = rng.random
    hits: list[tuple[int, int, str, int, int]] = []
    append = hits.append
    for start, end, base, run_len, p_err, deltas, cums in high:
        u = rand()
        if u < p_err:
            delta = deltas[0] if len(deltas) == 1 else _pick_delta(deltas, cums, u / p_err)
            append((start, end, base, run_len, delta))
    log1p = math.log1p
    u_max = 1.0 - 1e-15
    for n_items, inv_log_q, items in buckets:
        k = 0
        while True:
            u = rand()
            if u >= u_max:
                u = u_max
            k += int(log1p(-u) * inv_log_q)
            if k >= n_items:
                break
            start, end, base, run_len, deltas, cums = items[k]
            delta = deltas[0] if len(deltas) == 1 else _pick_delta(deltas, cums, rand())
            append((start, end, base, run_len, delta))
            k += 1
    return _apply_hits(seq, hits, edit_factory)


def apply_stutter_uncached(
    seq: str,
    runs: Sequence[tuple[int, int, str]],
    table: StutterTable,
    strand: str,
    rng: random.Random,
    strand_cache: dict[tuple[str, int], _EntrySpec],
    edit_factory: Callable[[int, str, int, int], _EditT],
) -> tuple[str, tuple[_EditT, ...]]:
    """Fast stutter pass for single-use reads (smears, chimeras, off-target slices)."""
    rand = rng.random
    sc_get = strand_cache.get
    parts: list[str] = []
    edits: list[_EditT] = []
    last = 0
    for start, end, base in runs:
        run_len = end - start
        entry = sc_get((base, run_len))
        if entry is None:
            entry = _resolve_error_entry(table, base, run_len, strand, strand_cache)
        p_err, deltas, cums = entry
        if p_err <= 0.0:
            continue
        u = rand()
        if u >= p_err:
            continue
        delta = deltas[0] if len(deltas) == 1 else _pick_delta(deltas, cums, u / p_err)
        new_len = run_len + delta
        if last < start:
            parts.append(seq[last:start])
        run = seq[start:end]
        parts.append(run[:new_len] if delta < 0 else run + run[-1] * delta)
        edits.append(edit_factory(start, base, run_len, new_len))
        last = end
    if not parts:
        return seq, ()
    if last < len(seq):
        parts.append(seq[last:])
    return "".join(parts), tuple(edits)


def runs_for_pcr_product(
    kind: str,
    seq: str,
    detail: str,
    amplicon: str,
    partner: str | None,
    full_runs: RunTuple,
    amp_runs_by_seq: Mapping[str, RunTuple],
    min_len: int,
) -> RunTuple | None:
    """Propagate precomputed homopolymer runs for smear/chimera/concatemer products."""
    if kind == "smear" and detail.startswith("deletion:"):
        s_str, _, r_str = detail[9:].partition("-")
        return join_homopolymer_runs(seq, full_runs, int(s_str), full_runs, int(r_str), min_len)
    if kind == "concatemer":
        return join_homopolymer_runs(seq, full_runs, len(amplicon), full_runs, 0, min_len)
    if kind == "chimera" and partner is not None and detail.startswith("junction:"):
        partner_runs = amp_runs_by_seq.get(partner)
        if partner_runs is not None:
            a_str, _, b_str = detail[9:].partition("|")
            return join_homopolymer_runs(
                seq, full_runs, int(a_str), partner_runs, int(b_str), min_len
            )
    return None


class FastStutterSession:
    """Caches homopolymer runs and compiled plans for hot templates in ``cycle_branching`` mode."""

    def __init__(
        self,
        table: StutterTable,
        amplicons: Sequence[str],
        amp_runs: Sequence[RunTuple],
        runs_fn: Callable[[str], RunTuple],
    ) -> None:
        self.table = table
        self.min_len = table.min_len
        self.runs_fn = runs_fn
        self.amp_runs_by_seq: dict[str, RunTuple] = dict(zip(amplicons, amp_runs, strict=True))
        self.entry_caches: dict[str, dict[tuple[str, int], _EntrySpec]] = {"+": {}, "-": {}}
        self._variant_runs: dict[tuple[int, int], RunTuple] = {
            (idx, 0): r for idx, r in enumerate(amp_runs)
        }
        self._seen: dict[tuple[int, int], int] = {}
        self._plans: dict[tuple[int, int, str], FastPlan] = {}

    def apply(
        self,
        seq: str,
        strand: str,
        rng: random.Random,
        edit_factory: Callable[[int, str, int, int], _EditT],
        *,
        runs: RunTuple | None = None,
        cache_key: tuple[int, int] | None = None,
    ) -> tuple[str, tuple[_EditT, ...]]:
        """Apply fast stutter, compiling only wild-type and repeated clonal templates."""
        if cache_key is not None:
            seen = self._seen.get(cache_key, 0) + 1
            self._seen[cache_key] = seen
            if seen >= 4 or cache_key[1] == 0:
                pkey = (cache_key[0], cache_key[1], strand)
                plan = self._plans.get(pkey)
                if plan is None:
                    tpl_runs = self._variant_runs.get(cache_key)
                    if tpl_runs is None:
                        tpl_runs = runs if runs is not None else self.runs_fn(seq)
                        self._variant_runs[cache_key] = tpl_runs
                    plan = compile_stutter_plan(
                        tpl_runs, self.table, strand, self.entry_caches[strand]
                    )
                    self._plans[pkey] = plan
                return apply_compiled_stutter(seq, plan, rng, edit_factory)
            if runs is None:
                runs = self._variant_runs.get(cache_key)
                if runs is None:
                    runs = self.runs_fn(seq)
                    if seen >= 2:
                        self._variant_runs[cache_key] = runs
        elif runs is None:
            runs = self.runs_fn(seq)
        return apply_stutter_uncached(
            seq, runs, self.table, strand, rng, self.entry_caches[strand], edit_factory
        )


def sample_branching_for_model(
    amplicon: str,
    bounds: Sequence[int],
    count: int,
    model: MoleculeModel,
    canonical_flags: Sequence[bool] | None,
    rng: random.Random,
) -> PcrBranchingSample:
    """Run ``sample_pcr_branching`` using parameters from ``model``."""
    return sample_pcr_branching(
        amplicon,
        bounds,
        count,
        pcr_cycles=model.pcr_cycles,
        pcr_cycle_efficiency=model.pcr_cycle_efficiency,
        pcr_initial_templates=model.pcr_initial_templates,
        pcr_slip_rate_per_cycle=model.pcr_slip_rate_per_cycle,
        unit_stutter_pmf=model.unit_stutter_pmf,
        interior_margin=model.unit_stutter_interior_margin,
        skip_noncanonical=model.unit_stutter_skip_noncanonical,
        rng=rng,
        canonical_flags=canonical_flags,
    )


def resolve_amplicon_slot(
    amplicon: str,
    partner: str | None,
    slot_idx: int,
    hap_idx: int,
    model: MoleculeModel,
    *,
    bounds_self: Sequence[int] | None,
    bounds_partner: Sequence[int] | None,
    partner_picker: Callable[[], tuple[str | None, Sequence[int] | None]] | None,
    canonical_flags: Sequence[bool] | None,
    branch_sample: PcrBranchingSample | None,
    full_runs: RunTuple | None,
    amp_runs_by_seq: Mapping[str, RunTuple],
    min_len: int,
    rng: random.Random,
) -> tuple[str, str, str, RunTuple | None, tuple[int, int] | None]:
    """Build one amplicon product slot and propagate its homopolymer runs."""
    kind, seq, detail = choose_pcr_product(
        amplicon,
        partner,
        smear_rate=model.smear_rate,
        smear_junction_beta=model.smear_junction_beta,
        smear_min_keep=model.smear_min_keep,
        chimera_rate=model.chimera_rate,
        chimera_mode=model.chimera_mode,
        concatemer_rate=model.concatemer_rate,
        rng=rng,
        bounds_self=bounds_self,
        bounds_partner=bounds_partner,
        partner_picker=partner_picker,
    )
    mol_runs: RunTuple | None = None
    cache_key: tuple[int, int] | None = None
    if kind == "full":
        if branch_sample is not None:
            lid, seq, detail = branch_sample.get_with_id(slot_idx)
            if detail:
                kind = "smear"
            cache_key = (hap_idx, lid)
            if lid == 0:
                mol_runs = full_runs
        else:
            if (
                model.pcr_stutter_mode == "independent"
                and model.unit_stutter_rate
                and bounds_self is not None
            ):
                slipped = unit_stutter(
                    amplicon,
                    bounds_self,
                    model.unit_stutter_rate,
                    model.unit_stutter_pmf,
                    rng,
                    interior_margin=model.unit_stutter_interior_margin,
                    skip_noncanonical=model.unit_stutter_skip_noncanonical,
                    canonical_flags=canonical_flags,
                )
                if slipped:
                    kind, (seq, detail) = "smear", slipped
            if seq is amplicon:
                mol_runs = full_runs
                cache_key = (hap_idx, 0)
    elif full_runs is not None:
        mol_runs = runs_for_pcr_product(
            kind, seq, detail, amplicon, partner, full_runs, amp_runs_by_seq, min_len
        )
    return kind, seq, detail, mol_runs, cache_key


def iter_offtarget_specs(
    sources: Sequence[tuple[int, int, str]],
    n_off: int,
    median_bp: int,
    sigma: float,
    min_len: int,
    runs_fn: Callable[[str], RunTuple] | None,
    rng: random.Random,
) -> Iterator[tuple[int, str, tuple[int, int], RunTuple | None]]:
    """Yield ``(hap, piece, span, runs)`` for ``n_off`` off-target molecules."""
    weights = [len(s[2]) for s in sources]
    src_runs = [runs_fn(s[2]) for s in sources] if runs_fn is not None else None
    src_ends = [[r[1] for r in sr] for sr in src_runs] if src_runs is not None else None
    src_indices = range(len(sources))
    log_median = math.log(median_bp)
    for _ in range(n_off):
        s_idx = rng.choices(src_indices, weights=weights)[0]
        hap, src_start, src_seq = sources[s_idx]
        length = min(len(src_seq), max(1, round(rng.lognormvariate(log_median, sigma))))
        start = rng.randrange(0, len(src_seq) - length + 1)
        piece = src_seq[start : start + length]
        span = (src_start + start, src_start + start + length)
        off_runs = (
            slice_homopolymer_runs(src_runs[s_idx], src_ends[s_idx], start, length, min_len)
            if src_runs is not None and src_ends is not None
            else None
        )
        yield hap, piece, span, off_runs


def validate_pcr_model_fields(model: MoleculeModel) -> None:
    """Validate PCR realism and Galton-Watson cycle-branching fields on ``MoleculeModel``."""
    for name in ("pcr_cycle_efficiency", "pcr_slip_rate_per_cycle"):
        value = getattr(model, name)
        if isinstance(value, bool) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    for int_name in ("unit_stutter_interior_margin", "pcr_cycles", "pcr_initial_templates"):
        val = getattr(model, int_name)
        min_val = 0 if int_name == "unit_stutter_interior_margin" else 1
        if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
            raise ValueError(f"{int_name} must be an integer >= {min_val}, got {val!r}")
    if not isinstance(model.unit_stutter_skip_noncanonical, bool):
        raise ValueError(
            "unit_stutter_skip_noncanonical must be a boolean, "
            f"got {model.unit_stutter_skip_noncanonical!r}"
        )
    if model.chimera_mode not in CHIMERA_MODES:
        raise ValueError(f"chimera_mode must be one of {CHIMERA_MODES}, got {model.chimera_mode!r}")
    if model.pcr_stutter_mode not in PCR_STUTTER_MODES:
        raise ValueError(
            f"pcr_stutter_mode must be one of {PCR_STUTTER_MODES}, got {model.pcr_stutter_mode!r}"
        )
    if model.pcr_stutter_mode == "cycle_branching" and model.unit_stutter_rate > 0.0:
        raise ValueError(
            "unit_stutter_rate must be 0 when pcr_stutter_mode == 'cycle_branching'; "
            "use pcr_slip_rate_per_cycle instead"
        )
