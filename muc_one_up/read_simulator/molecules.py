"""Template molecule model for truth-tracked long-read simulation.

Builds the molecules that pbsim3 template mode turns into reads. Each molecule
records its haplotype, product kind, strand, source interval and any injected
homopolymer edits, so every simulated read has exact truth.

The module is pure: no I/O, no external tools, and all randomness comes from an
injected :class:`random.Random`. Default :class:`MoleculeModel` values are a
no-op (full-length, forward-strand molecules without edits).

Strand convention: ``"+"`` means the molecule is read in the source orientation
(for MUC1 haplotypes, motif 1 -> motif 9 with C-runs read as C). Stutter keys
use the base and run length in source orientation plus the read strand, e.g.
``"C7|+"``.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import NamedTuple

from . import pcr_branching
from .pcr_branching import canonical_unit_flags as _canonical_unit_flags
from .stutter import Pmf, StutterFallback, StutterTable, parse_pmf
from .utils.sequence_utils import reverse_complement

__all__ = [
    "HpEdit",
    "Molecule",
    "MoleculeModel",
    "SourceInterval",
    "StutterFallback",
    "StutterTable",
    "apply_stutter",
    "build_amplicon_molecules",
    "build_fragment_molecules",
    "homopolymer_runs",
    "iter_amplicon_molecules",
    "iter_fragment_molecules",
    "reverse_complement",
]

_HP_RUN_REGEX: dict[int, re.Pattern[str]] = {}


@dataclass(frozen=True, slots=True)
class HpEdit:
    """One injected homopolymer length change.

    ``pos`` is 0-based in the product sequence before strand orientation, i.e.
    after any smear deletion, chimera junction or concatemer join.
    """

    pos: int
    base: str
    true_len: int
    new_len: int


class SourceInterval(NamedTuple):
    """A contiguous stretch of haplotype ``hap`` starting at 0-based ``start``."""

    hap: int
    start: int
    seq: str


@dataclass(frozen=True, slots=True)
class Molecule:
    """A simulated template molecule; ``seq`` is in sequencing orientation."""

    id: int
    hap: int  # 1-based haplotype of origin
    kind: str  # full | smear | chimera | concatemer | offtarget | fragment
    strand: str
    seq: str
    src_start: int
    src_end: int
    hp_edits: tuple[HpEdit, ...] = ()
    # smear "deletion:a-b", unit stutter "unit_stutter:-1:a-b", chimera "junction:a|b"
    detail: str = ""


@dataclass(frozen=True)
class MoleculeModel:
    """Library/molecule artefact rates. Defaults reproduce legacy full-length reads."""

    forward_frac: float = 1.0
    smear_rate: float = 0.0
    smear_junction_beta: tuple[float, float] = (2.0, 5.0)
    smear_min_keep: float = 0.15
    chimera_rate: float = 0.0
    concatemer_rate: float = 0.0
    offtarget_frac: float = 0.0
    offtarget_median_bp: int = 370
    offtarget_sigma: float = 0.5
    stutter: StutterTable | None = field(default=None)
    # Whole-unit PCR slippage of full products: P(slip) = rate * VNTR units (capped at 1),
    # slip size drawn from the signed-units pmf ({-1: ..., 1: ...}).
    unit_stutter_rate: float = 0.0
    unit_stutter_pmf: Pmf = ()
    # Opt-in v5+ realism controls (defaults preserve v1..v4 byte-identity).
    unit_stutter_interior_margin: int = 0
    unit_stutter_skip_noncanonical: bool = False
    chimera_mode: str = "fraction"
    # Opt-in Galton-Watson cycle-branching unit stutter (defaults keep "independent" untouched).
    pcr_stutter_mode: str = "independent"
    pcr_cycles: int = 25
    pcr_cycle_efficiency: float = 0.9
    pcr_initial_templates: int = 20
    pcr_slip_rate_per_cycle: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "forward_frac",
            "smear_rate",
            "smear_min_keep",
            "chimera_rate",
            "concatemer_rate",
            "unit_stutter_rate",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.smear_min_keep > pcr_branching.SMEAR_MAX_KEEP:
            raise ValueError(
                f"smear_min_keep must be in [0, {pcr_branching.SMEAR_MAX_KEEP}], "
                f"got {self.smear_min_keep}"
            )
        if not 0.0 <= self.offtarget_frac < 1.0:
            raise ValueError(f"offtarget_frac must be in [0, 1), got {self.offtarget_frac}")
        if self.smear_rate + self.chimera_rate + self.concatemer_rate > 1.0:
            raise ValueError("smear_rate + chimera_rate + concatemer_rate must not exceed 1")
        if (
            min(self.smear_junction_beta) <= 0
            or self.offtarget_median_bp < 1
            or self.offtarget_sigma <= 0
        ):
            raise ValueError(
                "smear_junction_beta, offtarget_median_bp and offtarget_sigma must be positive"
            )
        if self.unit_stutter_rate and not self.unit_stutter_pmf:
            raise ValueError("unit_stutter_rate > 0 requires unit_stutter_pmf")
        if self.unit_stutter_pmf:  # any |k| is allowed; a slip needs more than |k| units
            parse_pmf(dict(self.unit_stutter_pmf), "unit_stutter_pmf", run_len=10**9)
            if any(k == 0 for k, _ in self.unit_stutter_pmf):
                raise ValueError("unit_stutter_pmf must not contain 0 units")
        pcr_branching.validate_pcr_model_fields(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MoleculeModel:
        """Build from a JSON-like mapping; unknown keys are rejected.

        ``stutter_fallback`` (optional) configures how runs without a fitted
        ``stutter`` entry are resolved; see :mod:`.stutter`.
        """
        known = {f.name for f in fields(cls)} | {"stutter_fallback"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown molecule model keys: {sorted(unknown)}")
        kwargs = dict(data)
        fallback_data = kwargs.pop("stutter_fallback", None)
        if fallback_data is not None and kwargs.get("stutter") is None:
            raise ValueError("stutter_fallback requires a stutter table")
        if "stutter" in kwargs and kwargs["stutter"] is not None:
            fallback = (
                StutterFallback.from_dict(fallback_data)  # type: ignore[arg-type]
                if fallback_data is not None
                else None
            )
            kwargs["stutter"] = StutterTable.from_dict(
                kwargs["stutter"],  # type: ignore[arg-type]
                fallback=fallback,
            )
        if "unit_stutter_pmf" in kwargs:
            kwargs["unit_stutter_pmf"] = parse_pmf(
                kwargs["unit_stutter_pmf"],  # type: ignore[arg-type]
                "unit_stutter_pmf",
                run_len=10**9,
            )
        if "smear_junction_beta" in kwargs:
            kwargs["smear_junction_beta"] = tuple(kwargs["smear_junction_beta"])  # type: ignore[arg-type]
        return cls(**kwargs)  # type: ignore[arg-type]


def _homopolymer_pattern(min_len: int) -> re.Pattern[str]:
    eff = max(min_len, 1)
    pat = _HP_RUN_REGEX.get(eff)
    if pat is None:
        pat = re.compile(rf"([ACGT])\1{{{eff - 1},}}")
        _HP_RUN_REGEX[eff] = pat
    return pat


def homopolymer_runs(seq: str, min_len: int) -> Iterator[tuple[int, int, str]]:
    """Yield (start, end, base) of runs of one base with length >= min_len.

    Case is ignored (soft-masked ``cccC`` is a C4 run) and ``base`` is upper
    case. Runs of anything but A/C/G/T (e.g. ``N``) are unknown sequence, not
    homopolymers: they are not yielded, so they get no stutter and no
    protection from base-level errors.
    """
    pat = _homopolymer_pattern(min_len)
    target = seq if seq.isupper() else seq.upper()
    for m in pat.finditer(target):
        start, end = m.span()
        yield start, end, target[start]


def apply_stutter(
    seq: str,
    table: StutterTable,
    strand: str,
    rng: random.Random,
    *,
    runs: Sequence[tuple[int, int, str]] | None = None,
) -> tuple[str, tuple[HpEdit, ...]]:
    """Apply stutter to every homopolymer run of ``seq`` (source orientation)."""
    if runs is None:
        pat = _homopolymer_pattern(table.min_len)
        target = seq if seq.isupper() else seq.upper()
        runs = [(a, b, target[a]) for m in pat.finditer(target) for a, b in (m.span(),)]
    parts: list[str] = []
    edits: list[HpEdit] = []
    last = 0
    rand = rng.random
    cum_get = table._cum_resolved.get
    cum_for = table._cum_for
    for start, end, base in runs:
        run_len = end - start
        cum_pmf = cum_get((base, run_len, strand))
        if cum_pmf is None:
            cum_pmf = cum_for(base, run_len, strand)
        if not cum_pmf:
            continue
        draw = rand()
        delta = cum_pmf[-1][0]
        for d, cumulative in cum_pmf:
            if draw < cumulative:
                delta = d
                break
        if delta == 0:
            continue
        new_len = run_len + delta  # 0: the whole run is dropped (seen in real reads)
        parts.append(seq[last:start])
        # keep the run's own characters (case); a longer run repeats its last one
        run = seq[start:end]
        parts.append(run[:new_len] if delta < 0 else run + run[-1] * delta)
        edits.append(HpEdit(start, base, run_len, new_len))
        last = end
    if not parts:
        return seq, ()
    parts.append(seq[last:])
    return "".join(parts), tuple(edits)


def _finish(
    mol_id: int,
    hap: int,
    kind: str,
    source_seq: str,
    span: tuple[int, int],
    model: MoleculeModel,
    rng: random.Random,
    detail: str = "",
    runs: pcr_branching.RunTuple | None = None,
    fast_session: pcr_branching.FastStutterSession | None = None,
    cache_key: tuple[int, int] | None = None,
) -> Molecule:
    """Assign strand, apply stutter in source orientation, then orient for sequencing."""
    strand = "+" if rng.random() < model.forward_frac else "-"
    seq: str = source_seq
    edits: tuple[HpEdit, ...] = ()
    table = model.stutter
    if table is not None:
        if fast_session is not None:
            seq, edits = fast_session.apply(
                source_seq, strand, rng, HpEdit, runs=runs, cache_key=cache_key
            )
        else:
            seq, edits = apply_stutter(source_seq, table, strand, rng, runs=runs)
    if strand == "-":
        seq = reverse_complement(seq)
    return Molecule(mol_id, hap, kind, strand, seq, span[0], span[1], edits, detail)


def _lognormal_length(median: float, sigma: float, rng: random.Random) -> int:
    return max(1, round(rng.lognormvariate(math.log(median), sigma)))


def iter_amplicon_molecules(
    amplicons: Sequence[str],
    counts: Sequence[int],
    model: MoleculeModel,
    rng: random.Random,
    *,
    offtarget_sources: Sequence[SourceInterval] = (),
    unit_bounds: Sequence[Sequence[int]] = (),
    canonical_repeats: Collection[str] | None = None,
) -> Iterator[Molecule]:
    """Stream PCR amplicon molecules in deterministic order (see :func:`build_amplicon_molecules`)."""
    if len(amplicons) != len(counts):
        raise ValueError("amplicons and counts must have equal length")
    sources = [s for s in offtarget_sources if s.seq]
    if model.offtarget_frac and not sources:
        raise ValueError("offtarget_sources are required when offtarget_frac > 0")
    needs_unit_bounds = bool(
        model.unit_stutter_rate
        or (model.pcr_stutter_mode == "cycle_branching" and model.pcr_slip_rate_per_cycle)
    )
    if needs_unit_bounds and len(unit_bounds) != len(amplicons):
        raise ValueError("unit_bounds are required per amplicon when unit stutter is enabled")
    if (
        model.chimera_mode == "unit_boundary"
        and model.chimera_rate
        and len(amplicons) >= 2
        and len(unit_bounds) != len(amplicons)
    ):
        raise ValueError(
            "unit_bounds are required per amplicon when chimera_mode == 'unit_boundary'"
        )

    def _generate() -> Iterator[Molecule]:
        table = model.stutter
        min_len = table.min_len if table is not None else 0
        amp_runs = (
            [tuple(homopolymer_runs(a, min_len)) for a in amplicons] if table is not None else None
        )
        amp_runs_by_seq = dict(zip(amplicons, amp_runs, strict=True)) if amp_runs else {}
        fast_session = (
            pcr_branching.FastStutterSession(
                table, amplicons, amp_runs, lambda s: tuple(homopolymer_runs(s, min_len))
            )
            if table is not None
            and amp_runs is not None
            and model.pcr_stutter_mode == "cycle_branching"
            else None
        )
        canonical_set = (
            frozenset(r.upper() for r in canonical_repeats)
            if canonical_repeats is not None
            else None
        )
        canonical_flags_per_hap = (
            [
                _canonical_unit_flags(amp, bounds, canonical_set)
                for amp, bounds in zip(amplicons, unit_bounds, strict=True)
            ]
            if needs_unit_bounds and model.unit_stutter_skip_noncanonical
            else None
        )
        mol_id = 0
        for hap_index, (amplicon, count) in enumerate(zip(amplicons, counts, strict=True), start=1):
            idx = hap_index - 1
            bounds_self = unit_bounds[idx] if unit_bounds else None
            partner, bounds_partner, partner_picker = pcr_branching.select_chimera_partner(
                idx, amplicons, counts, unit_bounds, rng
            )
            full_runs = amp_runs[idx] if amp_runs is not None else None
            c_flags = canonical_flags_per_hap[idx] if canonical_flags_per_hap is not None else None
            branch_sample = (
                pcr_branching.sample_branching_for_model(
                    amplicon, unit_bounds[idx], count, model, c_flags, rng
                )
                if count > 0
                and model.pcr_stutter_mode == "cycle_branching"
                and model.pcr_slip_rate_per_cycle > 0
                else None
            )
            for slot_idx in range(count):
                mol_id += 1
                kind, seq, detail, mol_runs, cache_key = pcr_branching.resolve_amplicon_slot(
                    amplicon,
                    partner,
                    slot_idx,
                    idx,
                    model,
                    bounds_self=bounds_self,
                    bounds_partner=bounds_partner,
                    partner_picker=partner_picker,
                    canonical_flags=c_flags,
                    branch_sample=branch_sample,
                    full_runs=full_runs,
                    amp_runs_by_seq=amp_runs_by_seq,
                    min_len=min_len,
                    rng=rng,
                )
                yield _finish(
                    mol_id,
                    hap_index,
                    kind,
                    seq,
                    (0, len(amplicon)),
                    model,
                    rng,
                    detail,
                    runs=mol_runs,
                    fast_session=fast_session,
                    cache_key=cache_key,
                )
        if model.offtarget_frac:
            n_off = round(mol_id * model.offtarget_frac / (1.0 - model.offtarget_frac))
            runs_fn = (lambda s: tuple(homopolymer_runs(s, min_len))) if table is not None else None
            for hap, piece, span, off_runs in pcr_branching.iter_offtarget_specs(
                sources,
                n_off,
                model.offtarget_median_bp,
                model.offtarget_sigma,
                min_len,
                runs_fn,
                rng,
            ):
                mol_id += 1
                yield _finish(
                    mol_id,
                    hap,
                    "offtarget",
                    piece,
                    span,
                    model,
                    rng,
                    runs=off_runs,
                    fast_session=fast_session,
                )

    return _generate()


def build_amplicon_molecules(
    amplicons: Sequence[str],
    counts: Sequence[int],
    model: MoleculeModel,
    rng: random.Random,
    *,
    offtarget_sources: Sequence[SourceInterval] = (),
    unit_bounds: Sequence[Sequence[int]] = (),
    canonical_repeats: Collection[str] | None = None,
) -> list[Molecule]:
    """Build PCR amplicon molecules: ``counts[i]`` per haplotype plus artefacts.

    Each full-length slot becomes a smear, chimera (with two or more haplotypes)
    or concatemer product with the configured probabilities. A slot left
    full-length then slips by whole repeat units with ``unit_stutter_rate`` per
    unit; it needs ``unit_bounds[i]``, the VNTR unit boundaries of amplicon ``i``.
    Stutter products have kind ``smear`` (an off-peak product of one parent) and
    detail ``unit_stutter:<k>:<a>-<b>``: units ``[a, b)`` deleted (k < 0) or
    duplicated (k > 0) in amplicon coordinates. Off-target products are added on
    top (``offtarget_frac`` of the final total). Each is cut from one of
    ``offtarget_sources`` (chosen weighted by length), so it never crosses an
    interval end, and records that haplotype and its coordinates.
    """
    return list(
        iter_amplicon_molecules(
            amplicons,
            counts,
            model,
            rng,
            offtarget_sources=offtarget_sources,
            unit_bounds=unit_bounds,
            canonical_repeats=canonical_repeats,
        )
    )


def iter_fragment_molecules(
    sources: Sequence[str],
    n_molecules: int,
    length_median: float,
    length_sigma: float,
    model: MoleculeModel,
    rng: random.Random,
    *,
    allele_weights: Sequence[float] | None = None,
) -> Iterator[Molecule]:
    """Stream genomic fragment molecules in deterministic order."""
    if not sources or n_molecules < 0 or length_median <= 0 or length_sigma <= 0:
        raise ValueError("sources must be non-empty and length parameters positive")
    validated_weights: list[float] | None = None
    if allele_weights is not None:
        from .pcr_bias import validate_allele_weights

        validated_weights = validate_allele_weights(allele_weights, len(sources))

    def _generate() -> Iterator[Molecule]:
        hap_ids = range(1, len(sources) + 1)
        for mol_id in range(1, n_molecules + 1):
            length = _lognormal_length(length_median, length_sigma, rng)
            weights: Sequence[float]
            if validated_weights is None:
                weights = [len(s) + length - 1 for s in sources]
            else:
                weights = [
                    (len(s) + length - 1) * w
                    for s, w in zip(sources, validated_weights, strict=True)
                ]
            hap = rng.choices(hap_ids, weights=weights)[0]
            source = sources[hap - 1]
            offset = rng.randrange(-(length - 1), len(source))
            start, end = max(0, offset), min(len(source), offset + length)
            yield _finish(mol_id, hap, "fragment", source[start:end], (start, end), model, rng)

    return _generate()


def build_fragment_molecules(
    sources: Sequence[str],
    n_molecules: int,
    length_median: float,
    length_sigma: float,
    model: MoleculeModel,
    rng: random.Random,
    *,
    allele_weights: Sequence[float] | None = None,
) -> list[Molecule]:
    """Sample genomic fragments: log-normal length, uniform coverage across haplotypes.

    A fragment of length L starts uniformly in ``[-(L - 1), len(source))`` and is
    clipped to the source, as if the source were a window of a longer genome.
    The source is picked with weight ``len(source) + L - 1`` (optionally scaled
    by ``allele_weights`` for mosaic/unbalanced mixtures), so every base of every
    haplotype is covered proportionally to its weight regardless of allele length.
    Fragments overlapping a source end are shorter.
    """
    return list(
        iter_fragment_molecules(
            sources,
            n_molecules,
            length_median,
            length_sigma,
            model,
            rng,
            allele_weights=allele_weights,
        )
    )
