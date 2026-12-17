"""Simulate truth-tracked reads from template molecules.

A *sequencer* turns molecules into reads and reports which template each read
came from (Strategy pattern):

* :class:`PbsimRun` - one pbsim3 template-mode run for all molecules; single-pass
  output (ONT) is FASTQ, multi-pass output (PacBio) becomes HiFi via ccs; the
  read -> template map comes from the pbsim3 MAF.
* :class:`EmpiricalSequencer` - the calibrated in-process error channel
  (:mod:`.empirical_errors`), used when a read profile defines ``errors``.

Reads are then relabelled so every read carries molecule truth.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import itertools
import logging
import math
import multiprocessing
import os
import random
import sys
import threading
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.pool import ApplyResult
from pathlib import Path
from typing import Any, Protocol

from ..exceptions import ReadSimulationError
from .empirical_errors import EmpiricalErrorModel, apply_errors
from .molecules import Molecule
from .read_profiles import active_read_profile
from .read_truth import (
    TRUTH_COLUMNS,
    format_read_id,
    format_truth_line,
    parse_maf_files,
    relabel_reads,
    template_id,
)
from .wrappers.ccs_wrapper import run_ccs_consensus
from .wrappers.pbsim3_wrapper import run_pbsim3_template_simulation
from .wrappers.samtools_convert import convert_bam_to_fastq

_READ_PREFIX = "mol"
_PARALLEL_MIN_BATCH = 256
_PARALLEL_STREAM_CHUNK = 128
_HAS_FORK = "fork" in multiprocessing.get_all_start_methods()
_MP_START_METHOD = (
    "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
)


class Sequencer(Protocol):
    """Turns molecules into reads; returns FASTQ paths and a read -> template map."""

    def sequence(
        self, molecules: Sequence[Molecule], work_dir: Path, seed: int | None
    ) -> tuple[list[Path], dict[str, str]]: ...


@dataclass(frozen=True)
class PbsimRun:
    """Tool commands and error-model settings for one molecule simulation."""

    pbsim3_cmd: str
    samtools_cmd: str
    model_type: str
    model_file: str
    pass_num: int = 1
    accuracy_mean: float = 0.95
    difference_ratio: str | None = None
    ccs_cmd: str | None = None
    min_passes: int = 3
    min_rq: float = 0.99
    threads: int = 4

    def __post_init__(self) -> None:
        if self.pass_num > 1 and not self.ccs_cmd:
            raise ValueError("multi-pass (HiFi) simulation requires ccs_cmd")

    def sequence(
        self, molecules: Sequence[Molecule], work_dir: Path, seed: int | None
    ) -> tuple[list[Path], dict[str, str]]:
        templates = write_molecule_templates(molecules, work_dir / "molecules.fa")
        prefix = work_dir / "molecules"
        outputs = run_pbsim3_template_simulation(
            pbsim3_cmd=self.pbsim3_cmd,
            samtools_cmd=self.samtools_cmd,
            template_fasta=str(templates),
            model_type=self.model_type,
            model_file=self.model_file,
            output_prefix=str(prefix),
            pass_num=self.pass_num,
            accuracy_mean=self.accuracy_mean,
            seed=seed,
            difference_ratio=self.difference_ratio,
            id_prefix=_READ_PREFIX,
            threads=self.threads,
        )
        mafs = sorted(
            {*work_dir.glob(f"{prefix.name}*.maf"), *work_dir.glob(f"{prefix.name}*.maf.gz")}
        )
        mapping = parse_maf_files(mafs)
        return _to_fastqs(outputs, self, work_dir, seed), mapping


def write_molecule_templates(molecules: Sequence[Molecule], path: Path) -> Path:
    """Write one FASTA record per molecule, named by molecule id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for molecule in molecules:
            handle.write(f">{template_id(molecule.id)}\n{molecule.seq}\n")
    return path


def _to_fastqs(outputs: list[str], run: PbsimRun, work_dir: Path, seed: int | None) -> list[Path]:
    if run.pass_num == 1:
        return [Path(p) for p in outputs]
    assert run.ccs_cmd is not None  # guaranteed by PbsimRun.__post_init__
    fastqs = []
    for index, clr_bam in enumerate(outputs, start=1):
        hifi_bam = run_ccs_consensus(
            ccs_cmd=run.ccs_cmd,
            input_bam=clr_bam,
            output_bam=str(work_dir / f"hifi_{index:04d}.bam"),
            min_passes=run.min_passes,
            min_rq=run.min_rq,
            threads=run.threads,
            seed=None if seed is None else seed + index,
        )
        fastqs.append(
            Path(
                convert_bam_to_fastq(
                    samtools_cmd=run.samtools_cmd,
                    input_bam=hifi_bam,
                    output_fastq=str(work_dir / f"hifi_{index:04d}.fastq"),
                    threads=run.threads,
                )
            )
        )
    return fastqs


def simulate_molecule_reads(
    molecules: Iterable[Molecule],
    sequencer: Sequencer,
    work_dir: Path,
    out_fastq: Path,
    truth_tsv: Path,
    base: str,
    seed: int | None,
) -> int:
    """Sequence ``molecules``; write relabelled FASTQ and truth. Returns read count."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(sequencer, EmpiricalSequencer):
        count = sequencer.sequence_to_outputs(molecules, out_fastq, truth_tsv, base, seed)
        if count == 0:
            raise ReadSimulationError(
                "Simulation produced 0 reads from 0 molecules; check coverage, "
                "template lengths and ccs filters (min_passes, min_rq)"
            )
        logging.info("Simulated %d truth-tracked reads from %d molecules", count, count)
        return count
    mol_list = molecules if isinstance(molecules, Sequence) else list(molecules)
    fastqs, mapping = sequencer.sequence(mol_list, work_dir, seed)
    count = relabel_reads(fastqs, mapping, {m.id: m for m in mol_list}, base, out_fastq, truth_tsv)
    if count == 0:
        raise ReadSimulationError(
            f"Simulation produced 0 reads from {len(mol_list)} molecules; check coverage, "
            "template lengths and ccs filters (min_passes, min_rq)"
        )
    logging.info("Simulated %d truth-tracked reads from %d molecules", count, len(mol_list))
    return count


def stage_seed(seed: int | None, stage: str) -> int | None:
    """Stable per-stage seed derived from the user seed (None stays unseeded).

    The molecule model uses ``random.Random(seed)``; stages that draw from their
    own Python RNG use a derived seed so their stream is not a replay of the
    molecule stream.
    """
    if seed is None:
        return None
    digest = hashlib.sha256(f"{seed}:{stage}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def molecule_rng_seed(seed: int | None, mol_idx: int) -> int | None:
    """Deterministic per-molecule seed via blake2b for worker-invariant RNG."""
    if seed is None:
        return None
    digest = hashlib.blake2b(f"{seed}:{mol_idx}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


_WORKER_MODELS: dict[str, EmpiricalErrorModel] = {}
_WORKER_SEED: int | None = None


def _init_empirical_worker(models: dict[str, EmpiricalErrorModel], seed: int | None) -> None:
    global _WORKER_MODELS, _WORKER_SEED
    _WORKER_MODELS = models
    _WORKER_SEED = seed


def _apply_empirical_chunk(
    chunk: tuple[int, list[tuple[str, str]]],
) -> list[tuple[str, str]]:
    start_idx, items = chunk
    models = _WORKER_MODELS
    seed = _WORKER_SEED
    results: list[tuple[str, str]] = []
    append = results.append
    for offset, (seq, strand) in enumerate(items):
        mol_seed = molecule_rng_seed(seed, start_idx + offset)
        append(apply_errors(seq, models[strand], random.Random(mol_seed)))
    return results


def _can_use_fork() -> bool:
    return _HAS_FORK and threading.active_count() == 1


def _can_use_multiprocessing() -> bool:
    if _can_use_fork():
        return True
    main_mod = sys.modules.get("__main__")
    return getattr(main_mod, "__file__", None) != "<stdin>"


def _effective_workers(requested: int, total_len: int | None) -> int:
    cpu_cap = os.cpu_count() or 1
    capped = min(requested, cpu_cap)
    if capped <= 1 or not _can_use_multiprocessing():
        return 1
    if total_len is None:
        return min(capped, 2 if cpu_cap <= 4 else 4)
    if total_len < _PARALLEL_MIN_BATCH:
        return 1
    return min(capped, max(2, total_len // 3000))


def _iter_parallel_fork(
    molecules: Iterable[Molecule],
    models: dict[str, EmpiricalErrorModel],
    seed: int | None,
    workers: int,
    chunk_size: int,
) -> Iterator[tuple[Molecule, str, str]]:
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(
        processes=workers,
        initializer=_init_empirical_worker,
        initargs=(models, seed),
    ) as pool:
        in_flight: deque[tuple[list[Molecule], ApplyResult[list[tuple[str, str]]]]] = deque()
        max_in_flight = workers * 4
        mol_iter = iter(molecules)
        next_idx = 0
        exhausted = False
        while not exhausted or in_flight:
            while not exhausted and len(in_flight) < max_in_flight:
                chunk_mols = list(itertools.islice(mol_iter, chunk_size))
                if not chunk_mols:
                    exhausted = True
                    break
                payload = (next_idx, [(m.seq, m.strand) for m in chunk_mols])
                next_idx += len(chunk_mols)
                in_flight.append((chunk_mols, pool.apply_async(_apply_empirical_chunk, (payload,))))
            if in_flight:
                chunk_mols, res = in_flight.popleft()
                outputs = res.get()
                for mol, (read, qual) in zip(chunk_mols, outputs, strict=True):
                    yield mol, read, qual


def _iter_parallel_applied(
    molecules: Iterable[Molecule],
    models: dict[str, EmpiricalErrorModel],
    seed: int | None,
    workers: int,
    chunk_size: int,
) -> Iterator[tuple[Molecule, str, str]]:
    if _can_use_fork():
        yield from _iter_parallel_fork(molecules, models, seed, workers, chunk_size)
        return
    ctx = multiprocessing.get_context(_MP_START_METHOD)
    if _MP_START_METHOD == "forkserver":
        with contextlib.suppress(RuntimeError, ValueError):
            ctx.set_forkserver_preload(["muc_one_up.read_simulator.molecule_pipeline"])
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_empirical_worker,
        initargs=(models, seed),
    ) as executor:
        in_flight: deque[tuple[list[Molecule], Future[list[tuple[str, str]]]]] = deque()
        max_in_flight = workers * 4
        mol_iter = iter(molecules)
        next_idx = 0
        exhausted = False
        while not exhausted or in_flight:
            while not exhausted and len(in_flight) < max_in_flight:
                chunk_mols = list(itertools.islice(mol_iter, chunk_size))
                if not chunk_mols:
                    exhausted = True
                    break
                payload = (next_idx, [(m.seq, m.strand) for m in chunk_mols])
                next_idx += len(chunk_mols)
                in_flight.append((chunk_mols, executor.submit(_apply_empirical_chunk, payload)))
            if in_flight:
                chunk_mols, fut = in_flight.popleft()
                outputs = fut.result()
                for mol, (read, qual) in zip(chunk_mols, outputs, strict=True):
                    yield mol, read, qual


@dataclass(frozen=True)
class EmpiricalSequencer:
    """Calibrated in-process error channel; one read per molecule."""

    model: EmpiricalErrorModel
    workers: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError(f"workers must be an integer >= 1, got {self.workers!r}")

    def _iter_applied(
        self,
        molecules: Iterable[Molecule],
        models: dict[str, EmpiricalErrorModel],
        seed: int | None,
    ) -> Iterator[tuple[Molecule, str, str]]:
        if isinstance(molecules, Sequence):
            eff_workers = _effective_workers(self.workers, len(molecules))
            if eff_workers <= 1:
                for mol_idx, molecule in enumerate(molecules):
                    mol_rng = random.Random(molecule_rng_seed(seed, mol_idx))
                    read, qual = apply_errors(molecule.seq, models[molecule.strand], mol_rng)
                    yield molecule, read, qual
                return
            chunk_size = max(64, min(256, len(molecules) // (eff_workers * 4)))
            yield from _iter_parallel_applied(molecules, models, seed, eff_workers, chunk_size)
            return

        eff_workers = _effective_workers(self.workers, None)
        if eff_workers <= 1:
            for mol_idx, molecule in enumerate(molecules):
                mol_rng = random.Random(molecule_rng_seed(seed, mol_idx))
                read, qual = apply_errors(molecule.seq, models[molecule.strand], mol_rng)
                yield molecule, read, qual
            return

        it = iter(molecules)
        head = list(itertools.islice(it, _PARALLEL_MIN_BATCH))
        if len(head) < _PARALLEL_MIN_BATCH:
            for mol_idx, molecule in enumerate(head):
                mol_rng = random.Random(molecule_rng_seed(seed, mol_idx))
                read, qual = apply_errors(molecule.seq, models[molecule.strand], mol_rng)
                yield molecule, read, qual
            return
        yield from _iter_parallel_applied(
            itertools.chain(head, it), models, seed, eff_workers, _PARALLEL_STREAM_CHUNK
        )

    def sequence(
        self, molecules: Sequence[Molecule], work_dir: Path, seed: int | None
    ) -> tuple[list[Path], dict[str, str]]:
        fastq = work_dir / "empirical.fastq"
        models = {strand: self.model.for_strand(strand) for strand in ("+", "-")}
        if self.model.rng_mode == "per_base_v1":
            rng = random.Random(stage_seed(seed, "errors"))
            with open(fastq, "w") as handle:
                for molecule in molecules:
                    read, qual = apply_errors(molecule.seq, models[molecule.strand], rng)
                    handle.write(f"@{template_id(molecule.id)}\n{read}\n+\n{qual}\n")
        else:
            with open(fastq, "w") as handle:
                for molecule, read, qual in self._iter_applied(molecules, models, seed):
                    handle.write(f"@{template_id(molecule.id)}\n{read}\n+\n{qual}\n")
        names = {template_id(m.id): template_id(m.id) for m in molecules}
        return [fastq], names

    def sequence_to_outputs(
        self,
        molecules: Iterable[Molecule],
        out_fastq: Path,
        truth_tsv: Path,
        base: str,
        seed: int | None,
    ) -> int:
        """Stream molecules directly to final relabelled FASTQ and gzipped truth TSV."""
        models = {strand: self.model.for_strand(strand) for strand in ("+", "-")}
        out_fastq.parent.mkdir(parents=True, exist_ok=True)
        truth_tsv.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        if self.model.rng_mode == "per_base_v1":
            with open(out_fastq, "w") as fq_out, gzip.open(truth_tsv, "wt") as truth_out:
                truth_out.write("\t".join(TRUTH_COLUMNS) + "\n")
                rng = random.Random(stage_seed(seed, "errors"))
                for molecule in molecules:
                    read, qual = apply_errors(molecule.seq, models[molecule.strand], rng)
                    read_id = format_read_id(base, molecule)
                    fq_out.write(f"@{read_id}\n{read}\n+\n{qual}\n")
                    truth_out.write(format_truth_line(read_id, molecule))
                    count += 1
        else:
            with (
                open(out_fastq, "w") as fq_out,
                gzip.open(truth_tsv, "wt", compresslevel=1) as truth_out,
            ):
                truth_out.write("\t".join(TRUTH_COLUMNS) + "\n")
                for molecule, read, qual in self._iter_applied(molecules, models, seed):
                    read_id = format_read_id(base, molecule)
                    fq_out.write(f"@{read_id}\n{read}\n+\n{qual}\n")
                    truth_out.write(format_truth_line(read_id, molecule))
                    count += 1
        return count


def _resolve_workers(config: Mapping[str, Any], pbsim: PbsimRun, platform: str) -> int:
    cpu_cap = os.cpu_count() or 1
    sim = str((config.get("read_simulation") or {}).get("simulator", "")).lower()
    if sim == "amplicon" or (not sim and platform == "pacbio"):
        primary_sections: tuple[str, ...] = ("pacbio_params",)
    elif sim == "ont-fragments":
        primary_sections = ("ont_fragment_params", "ont_amplicon_params")
    else:
        primary_sections = ("ont_amplicon_params",)
    sections: list[Mapping[str, Any]] = [
        *(
            section
            for name in primary_sections
            if isinstance((section := config.get(name)), Mapping)
        ),
        *(
            section
            for name in ("read_simulation", "tools")
            if isinstance((section := config.get(name)), Mapping)
        ),
        config,
    ]
    for section in sections:
        for key in ("workers", "threads"):
            raw = section.get(key)
            if raw is not None:
                if (
                    isinstance(raw, bool)
                    or not isinstance(raw, int | float)
                    or not math.isfinite(raw)
                    or int(raw) < 1
                ):
                    raise ValueError(f"{key} must be an integer >= 1, got {raw!r}")
                return min(int(raw), cpu_cap)
    return min(max(1, int(pbsim.threads)), cpu_cap)


def sequencer_for(config: Mapping[str, Any], pbsim: PbsimRun) -> Sequencer:
    """Empirical channel when the active read profile defines ``errors``, else pbsim3."""
    profile = active_read_profile(config)
    if profile is not None and profile.errors is not None:
        workers = _resolve_workers(config, pbsim, profile.platform)
        return EmpiricalSequencer(profile.errors, workers=workers)
    return pbsim
