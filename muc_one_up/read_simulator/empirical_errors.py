"""Empirical long-read error channel calibrated to real-data aggregate statistics.

pbsim3's ONT models cannot reach R10.4.1 sup accuracy in template mode (error
floor ~3.5-4% with ~16-22% C7 length errors, against ~2.1% and 11-48% measured
per strand). This channel reproduces measured rates directly:

* mismatches, insertions and deletions at per-base rates outside homopolymer
  runs (runs >= ``hp_min_len`` are left to the molecule model's stutter table,
  so the table equals the measured homopolymer spectrum without deconvolution);
* indel lengths from measured distributions;
* optional per-strand rates (``strand_rates``), because real R10 errors are
  strand-asymmetric (#131); the read strand selects them;
* per-read error variation as a log-normal multiplier (mean 1);
* Phred qualities from the read's error rate, scaled by ``q_scale`` because
  basecaller qualities over-promise (observed error ~1.4x Q-predicted).

Pure Python with an injected RNG; deterministic per seed.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from .molecules import _homopolymer_pattern
from .stutter import MIN_RUN_LEN

_BASES = "ACGT"
_BASE_BIT = {"A": 1, "C": 2, "G": 4, "T": 8}
_ALLOWED: tuple[str, ...] = tuple(
    "".join(b for bit, b in ((1, "A"), (2, "C"), (4, "G"), (8, "T")) if not (mask & bit))
    for mask in range(16)
)
_MISMATCH: tuple[dict[str, str], ...] = tuple(
    {ch: (allowed.replace(b, "") or allowed) for b in _BASES for ch in (b, b.lower())}
    for allowed in _ALLOWED
)
_MAX_RATE = 0.2
_RATES = ("mismatch_rate", "insertion_rate", "deletion_rate")


def _pmf(
    data: Mapping[int, float] | Mapping[str, float], name: str
) -> tuple[tuple[int, float], ...]:
    items = tuple(sorted((int(k), float(v)) for k, v in data.items()))
    if (
        not items
        or any(k < 1 or p < 0 for k, p in items)
        or not math.isclose(sum(p for _, p in items), 1.0, abs_tol=1e-6)
    ):
        raise ValueError(f"{name} must map lengths >= 1 to probabilities that sum to 1")
    return items


def _cum_pmf(items: tuple[tuple[int, float], ...]) -> tuple[tuple[int, float], ...]:
    acc = 0.0
    return tuple((value, (acc := acc + prob)) for value, prob in items)


def _draw_cum(cum_pmf: tuple[tuple[int, float], ...], rand: Callable[[], float]) -> int:
    draw = rand()
    for value, cumulative in cum_pmf:
        if draw < cumulative:
            return value
    return cum_pmf[-1][0]


@dataclass(frozen=True)
class EmpiricalErrorModel:
    """Per-base error rates for non-homopolymer positions plus quality model."""

    mismatch_rate: float
    insertion_rate: float
    deletion_rate: float
    insertion_len_pmf: Mapping[int, float]
    deletion_len_pmf: Mapping[int, float]
    read_error_sigma: float = 0.45
    q_scale: float = 0.7
    hp_min_len: int = MIN_RUN_LEN
    # {"+"|"-": {rate name: value}}; overrides the rates above for reads of that strand
    strand_rates: Mapping[str, Mapping[str, float]] | None = None
    _ins_cum: tuple[tuple[int, float], ...] = field(
        init=False, compare=False, repr=False, hash=False
    )
    _del_cum: tuple[tuple[int, float], ...] = field(
        init=False, compare=False, repr=False, hash=False
    )

    def __post_init__(self) -> None:
        for name in _RATES:
            value = getattr(self, name)
            if not 0.0 <= value <= _MAX_RATE:
                raise ValueError(f"{name} must be in [0, {_MAX_RATE}], got {value}")
        if self.read_error_sigma < 0 or not 0 < self.q_scale <= 1 or self.hp_min_len < 2:
            raise ValueError(
                "read_error_sigma >= 0, q_scale in (0, 1] and hp_min_len >= 2 required"
            )
        ins_items = _pmf(self.insertion_len_pmf, "insertion_len_pmf")
        del_items = _pmf(self.deletion_len_pmf, "deletion_len_pmf")
        object.__setattr__(self, "insertion_len_pmf", dict(ins_items))
        object.__setattr__(self, "deletion_len_pmf", dict(del_items))
        object.__setattr__(self, "_ins_cum", _cum_pmf(ins_items))
        object.__setattr__(self, "_del_cum", _cum_pmf(del_items))
        if self.strand_rates is not None:
            rates = {s: dict(r) for s, r in self.strand_rates.items()}
            if set(rates) - {"+", "-"} or any(set(r) - set(_RATES) for r in rates.values()):
                raise ValueError(f"strand_rates must map '+'/'-' to a subset of {_RATES}")
            object.__setattr__(self, "strand_rates", rates)
            for strand in rates:
                self.for_strand(strand)  # validates the per-strand rates

    def for_strand(self, strand: str) -> EmpiricalErrorModel:
        """The model for reads of ``strand``: its ``strand_rates`` applied, if any."""
        if not self.strand_rates:
            return self
        rates: dict[str, Any] = dict(self.strand_rates.get(strand, {}))
        return replace(self, **rates, strand_rates=None)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> EmpiricalErrorModel:
        unknown = set(data) - {f.name for f in fields(cls) if f.init}
        if unknown:
            raise ValueError(f"unknown error model keys: {sorted(unknown)}")
        return cls(**data)  # type: ignore[arg-type]

    @property
    def total_rate(self) -> float:
        return self.mismatch_rate + self.insertion_rate + self.deletion_rate

    def __hash__(self) -> int:
        return hash(
            (
                self.mismatch_rate,
                self.insertion_rate,
                self.deletion_rate,
                tuple(sorted(self.insertion_len_pmf.items())),
                tuple(sorted(self.deletion_len_pmf.items())),
                self.read_error_sigma,
                self.q_scale,
                self.hp_min_len,
                tuple(
                    sorted(
                        (k, tuple(sorted(v.items()))) for k, v in (self.strand_rates or {}).items()
                    )
                ),
            )
        )


def _read_multiplier(model: EmpiricalErrorModel, rng: random.Random) -> float:
    if model.read_error_sigma == 0:
        return 1.0
    sigma = model.read_error_sigma
    return math.exp(rng.gauss(-sigma * sigma / 2.0, sigma))  # log-normal with mean 1


def _quality(rate: float, length: int, model: EmpiricalErrorModel, rng: random.Random) -> str:
    if length <= 0:
        return ""
    phred = -10.0 * math.log10(max(rate * model.q_scale, 1e-4))
    # shortcut: tile 64-base Gaussian chunk across read, upgrade if position-specific Phred waves needed
    chunk_size = min(length, 64)
    gauss = rng.gauss
    chunk = "".join(
        [chr(33 + min(40, max(2, round(gauss(phred, 2.0))))) for _ in range(chunk_size)]
    )
    repeats, rem = divmod(length, chunk_size)
    return chunk * repeats + chunk[:rem]


def apply_errors(
    seq: str, model: EmpiricalErrorModel, rng: random.Random, events: Counter[str] | None = None
) -> tuple[str, str]:
    """Return (read, qualities) for one molecule sequence.

    If ``events`` is given, it is incremented with ``mismatch``, ``insertion`` and
    ``deletion`` event counts and ``exposed`` (non-homopolymer bases).
    """
    scale = _read_multiplier(model, rng)
    n = len(seq)
    if n == 0:
        return "", ""
    p_del = min(_MAX_RATE, model.deletion_rate * scale)
    p_ins = p_del + min(_MAX_RATE, model.insertion_rate * scale)
    p_mm = p_ins + min(_MAX_RATE, model.mismatch_rate * scale)
    ins_cum = model._ins_cum
    del_cum = model._del_cum
    out: list[str] = []
    chunk_start = 0
    gap_start = 0
    left_bit = 0
    exposed = deletions = insertions = mismatches = 0
    rand = rng.random
    choice = rng.choice
    base_bit = _BASE_BIT
    allowed_tbl = _ALLOWED
    mismatch_tbl = _MISMATCH
    pat = _homopolymer_pattern(model.hp_min_len)
    target = seq if seq.isupper() else seq.upper()
    for m in itertools.chain(pat.finditer(target), (None,)):
        if m is None:
            run_start = run_end = n
            right_bit = 0
        else:
            run_start, run_end = m.span()
            right_bit = base_bit[target[run_start]]
        if gap_start < run_start:
            last_idx = run_start - 1
            del_limit = last_idx if right_bit else run_start
            exposed += run_start - gap_start
            i = gap_start
            while i < run_start:
                draw = rand()
                if draw >= p_mm:
                    i += 1
                    continue
                # Unprotected neighbours of a run: never deleted, never become (or insert)
                # the run's base, so channel errors cannot lengthen a run untracked.
                gmask = (left_bit if i == gap_start else 0) | (right_bit if i == last_idx else 0)
                if draw < p_del:
                    if not gmask:
                        deletions += 1
                        if chunk_start < i:
                            out.append(seq[chunk_start:i])
                        # Stop at the next protected or guard base.
                        new_i = min(del_limit, i + _draw_cum(del_cum, rand))
                        exposed -= new_i - i - 1
                        i = new_i
                        chunk_start = i
                        continue
                    i += 1
                    continue
                if draw < p_ins:
                    insertions += 1
                    out.append(seq[chunk_start : i + 1])
                    allowed = allowed_tbl[gmask]
                    ins_len = _draw_cum(ins_cum, rand)
                    if ins_len == 1:
                        out.append(choice(allowed))
                    else:
                        out.extend(choice(allowed) for _ in range(ins_len))
                    i += 1
                    chunk_start = i
                else:
                    mismatches += 1
                    if chunk_start < i:
                        out.append(seq[chunk_start:i])
                    base = seq[i]
                    out.append(choice(mismatch_tbl[gmask].get(base, allowed_tbl[gmask])))
                    i += 1
                    chunk_start = i
        gap_start = run_end
        left_bit = right_bit
    if chunk_start == 0:
        read = seq
    else:
        if chunk_start < n:
            out.append(seq[chunk_start:n])
        read = "".join(out)
    if events is not None:
        if exposed:
            events["exposed"] += exposed
        if deletions:
            events["deletion"] += deletions
        if insertions:
            events["insertion"] += insertions
        if mismatches:
            events["mismatch"] += mismatches
    return read, _quality(model.total_rate * scale, len(read), model, rng)
