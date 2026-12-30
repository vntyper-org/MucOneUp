"""Shared amplicon extraction and preparation stages.

Used by both PacBio and ONT amplicon pipelines. Handles:
- Diploid detection and haplotype extraction
- Primer-based amplicon extraction
- PCR bias coverage split
- Template FASTA generation
- Truth-tracked molecule simulation (read profiles / --track-read-source)
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from Bio import SeqIO

from ..analysis.frameshift import segment_vntr_unit_bounds
from ..exceptions import ValidationError
from ..simulation_statistics import get_haplotype_vntr_bounds
from .molecule_pipeline import EmpiricalSequencer, Sequencer, simulate_molecule_reads
from .molecules import (
    MoleculeModel,
    SourceInterval,
    build_amplicon_molecules,
    iter_amplicon_molecules,
)
from .pcr_bias import PCRBiasModel
from .read_profiles import active_read_profile
from .utils.amplicon_extractor import AmpliconExtractor
from .utils.template_generator import generate_template_fasta


@dataclass
class AmpliconPrep:
    """Result of amplicon extraction and preparation stages."""

    allele_templates: list[Path]
    allele_coverages: list[int]
    output_dir: Path
    output_base: str
    intermediate_files: list[str] = field(default_factory=list)
    is_diploid: bool = False
    amplicon_sequences: list[str] = field(default_factory=list)
    haplotype_sequences: list[str] = field(default_factory=list)


def parse_expected_product_range(
    expected_range: Any,
) -> tuple[int, int] | None:
    """Validate and parse amplicon expected_product_range into a (min, max) tuple."""
    if expected_range is None:
        return None
    if len(expected_range) != 2:
        raise ValueError(
            "amplicon_params.expected_product_range must contain exactly "
            "2 values: [min_product_size, max_product_size]"
        )
    return (int(expected_range[0]), int(expected_range[1]))


def extract_and_prepare_amplicons(
    *,
    input_fa: str,
    forward_primer: str,
    reverse_primer: str,
    total_coverage: int,
    work_dir: Path,
    expected_product_range: tuple[int, int] | None = None,
    pcr_bias_config: dict[str, Any] | None = None,
    seed: int | None = None,
    generate_templates: bool = True,
    allele_weights: Sequence[float] | None = None,
) -> AmpliconPrep:
    """Extract amplicons and prepare template FASTAs for simulation.

    Stages:
    1. Parse input FASTA once and detect ploidy
    2. Extract amplicon via primer binding sites
    3. Compute PCR bias coverage split (diploid or weighted multi-haplotype)
    4. Generate template FASTAs (N copies per allele) when ``generate_templates`` is True

    Args:
        input_fa: Path to input FASTA (haploid, diploid, or multi-haplotype with allele_weights).
        forward_primer: Forward primer sequence.
        reverse_primer: Reverse primer sequence.
        total_coverage: Total number of template molecules.
        work_dir: Working directory for intermediate files.
        expected_product_range: Optional (min, max) expected amplicon size.
        pcr_bias_config: PCR bias config dict (preset, stochastic, etc.).
        seed: Random seed for reproducibility.
        generate_templates: When False, skip writing ``amplicon_hap*.fa`` and
            ``template_hap*.fa`` (unused by truth-tracked/empirical paths).
        allele_weights: Optional per-haplotype starting molar weights (e.g.
            ``[0.5, 0.35, 0.15]`` for mosaicism). When None, the exact legacy
            haploid/diploid split is preserved.

    Returns:
        AmpliconPrep with template paths, coverage per allele, etc.
    """
    intermediate_files: list[str] = []

    # STAGE 1: Parse input FASTA once and validate sequence count
    input_path = Path(input_fa)
    if not input_path.exists():
        raise ValidationError(f"Reference file not found: {input_path}")
    if not input_path.is_file():
        raise ValidationError(f"Reference path is not a file: {input_path}")
    try:
        with open(input_path) as fh:
            records = list(SeqIO.parse(fh, "fasta"))
    except Exception as e:
        raise ValidationError(f"Failed to parse FASTA file {input_path}: {e}") from e
    if not records:
        raise ValidationError(f"FASTA file is empty: {input_path}")
    if len(records) > 2 and allele_weights is None:
        raise ValidationError(
            f"Reference {input_fa} has {len(records)} sequences, but maximum 2 allowed "
            "(provide allele_weights for multi-haplotype/mosaic mixtures)"
        )

    diploid = len(records) == 2
    haplotype_sequences = [str(rec.seq) for rec in records]
    if len(records) > 2:
        logging.info("STAGE 1: Loaded %d haplotypes for weighted mixture", len(records))
    elif diploid:
        logging.info("STAGE 1: Loaded 2 haplotypes from diploid reference")
    else:
        logging.info("STAGE 1: Haploid reference loaded")

    # STAGE 2: Amplicon extraction per haplotype
    logging.info("STAGE 2: Extracting amplicons via primer binding sites")

    extractor = AmpliconExtractor(
        forward_primer=forward_primer,
        reverse_primer=reverse_primer,
        expected_product_range=expected_product_range,
    )

    amplicon_results = []
    for i, (rec, seq) in enumerate(zip(records, haplotype_sequences, strict=True), 1):
        amp_out = str(work_dir / f"amplicon_hap{i}.fa") if generate_templates else None
        result = extractor.extract_sequence(seq, rec.id, output_path=amp_out)
        amplicon_results.append(result)
        logging.info("  Haplotype %d amplicon: %d bp", i, result.length)

    # STAGE 3: PCR bias coverage split
    pcr_model = PCRBiasModel.from_config(pcr_bias_config or {})

    if allele_weights is not None:
        logging.info(
            "STAGE 3: Computing weighted PCR bias coverage split (%d alleles)", len(records)
        )
        allele_counts = pcr_model.compute_multi_allele_split(
            total_coverage,
            [r.length for r in amplicon_results],
            allele_weights=allele_weights,
            seed=seed,
        )
        logging.info("  Weighted coverage split: %s (total=%d)", allele_counts, total_coverage)
    elif diploid:
        if total_coverage < 2:
            raise ValueError(
                f"Diploid amplicon simulation requires total_coverage >= 2, got {total_coverage}"
            )
        logging.info("STAGE 3: Computing PCR bias coverage split")
        n1, n2 = pcr_model.compute_coverage_split(
            total_coverage,
            amplicon_results[0].length,
            amplicon_results[1].length,
            seed=seed,
        )
        count1 = min(max(1, n1), total_coverage - 1)
        allele_counts = [count1, total_coverage - count1]
        if n1 == 0 or n2 == 0:
            logging.warning(
                "PCR bias produced 0 reads for one allele at coverage=%d. "
                "Each allele will receive at least 1 read.",
                total_coverage,
            )
        logging.info(
            "  Coverage split: allele1=%d, allele2=%d (total=%d)",
            allele_counts[0],
            allele_counts[1],
            total_coverage,
        )
    else:
        logging.info("STAGE 3: Haploid — full coverage to single allele")
        allele_counts = [total_coverage]

    # STAGE 4: Template FASTA generation (skipped on truth-tracked/empirical paths)
    template_fastas: list[Path] = []
    if generate_templates:
        logging.info("STAGE 4: Generating template FASTAs")
        for i, (amp_result, count) in enumerate(
            zip(amplicon_results, allele_counts, strict=False), 1
        ):
            if count <= 0:
                logging.info("  Haplotype %d: 0 copies — skipping template FASTA", i)
                continue
            template_out = work_dir / f"template_hap{i}.fa"
            generate_template_fasta(amp_result.fasta_path, count, str(template_out))
            template_fastas.append(template_out)
            logging.info(
                "  Haplotype %d: %d copies of %d bp amplicon",
                i,
                count,
                amp_result.length,
            )

    return AmpliconPrep(
        allele_templates=template_fastas,
        allele_coverages=allele_counts,
        output_dir=work_dir,
        output_base="amplicon",
        intermediate_files=intermediate_files,
        is_diploid=diploid,
        amplicon_sequences=[r.sequence for r in amplicon_results],
        haplotype_sequences=haplotype_sequences,
    )


def truth_tracked_model(config: dict[str, Any], tracking_requested: bool) -> MoleculeModel | None:
    """Molecule model for the truth-tracked path, or None for legacy simulation.

    Tracking is requested by a source tracker (``tracking_requested``) or by
    ``read_simulation.track_read_source`` in the config (set by the CLI).

    An active read profile supplies its model. Tracking without a profile uses the
    no-op model (full-length, forward-strand molecules) so reads get truth
    without changing the error model.
    """
    profile = active_read_profile(config)
    if profile is not None:
        return profile.molecules
    tracking = tracking_requested or bool(
        config.get("read_simulation", {}).get("track_read_source", False)
    )
    return MoleculeModel() if tracking else None


def offtarget_intervals(
    haplotypes: list[str],
    amplicons: list[str],
    *,
    active_counts: Sequence[int] | None = None,
) -> list[SourceInterval]:
    """Flanks outside each haplotype's amplicon, kept separate with haplotype coordinates.

    Off-target products must come from real contiguous sequence; joining the
    flanks would invent a junction that looks like a VNTR deletion. When
    ``active_counts`` is provided, haplotypes with ``count <= 0`` (e.g. a
    zero-weight mosaic allele) are excluded while preserving 1-based haplotype
    indices of active alleles.
    """
    intervals: list[SourceInterval] = []
    for hap, (seq, amplicon) in enumerate(zip(haplotypes, amplicons, strict=True), start=1):
        if active_counts is not None and active_counts[hap - 1] <= 0:
            continue
        pos = seq.find(amplicon)
        if pos < 0:
            raise ValueError(f"amplicon not found in haplotype {hap}")
        end = pos + len(amplicon)
        intervals += [SourceInterval(hap, 0, seq[:pos]), SourceInterval(hap, end, seq[end:])]
    intervals = [i for i in intervals if i.seq]
    if not intervals:
        raise ValueError(
            "offtarget_frac > 0 but the haplotypes have no flanking sequence outside the amplicon"
        )
    return intervals


def vntr_unit_bounds(
    haplotypes: list[str], amplicons: list[str], config: dict[str, Any]
) -> list[list[int]]:
    """VNTR repeat-unit boundaries (unit starts plus VNTR end) per amplicon, amplicon frame.

    The VNTR is the haplotype minus the config's left/right constants, as in the
    simulation statistics. Units are segmented left-to-right against canonical
    config repeats with resynchronization after mutated or SNP-carrying units,
    preserving exact identical bounds on 0/1-mutation alleles while avoiding
    multi-mutation block collapse.
    """
    repeats = {s.upper() for s in config.get("repeats", {}).values()}
    unit_lens = {len(s) for s in repeats}
    if len(unit_lens) != 1:
        raise ValueError("unit stutter needs config repeats of one common length")
    unit = unit_lens.pop()
    bounds = []
    for hap, (seq, amplicon) in enumerate(zip(haplotypes, amplicons, strict=True), start=1):
        pos = seq.find(amplicon)
        start, end = get_haplotype_vntr_bounds(seq, config)
        if pos < 0 or start < pos or end > pos + len(amplicon) or end - start < unit:
            raise ValueError(f"haplotype {hap}: the VNTR is not inside the amplicon")
        units = segment_vntr_unit_bounds(seq[start:end], repeats, unit_len=unit)
        bounds.append([start - pos + b for b in units])
    return bounds


def simulate_truth_tracked_amplicons(
    prep: AmpliconPrep,
    model: MoleculeModel,
    sequencer: Sequencer,
    work_dir: Path,
    out_fastq: Path,
    truth_tsv: Path,
    base: str,
    seed: int | None,
    config: dict[str, Any] | None = None,
) -> int:
    """Build amplicon molecules for ``prep`` and simulate reads with per-read truth.

    ``config`` locates the VNTR repeat units; it is required for unit stutter
    and unit-boundary chimeras.
    """
    offtarget_sources = (
        offtarget_intervals(
            prep.haplotype_sequences,
            prep.amplicon_sequences,
            active_counts=prep.allele_coverages,
        )
        if model.offtarget_frac
        else ()
    )
    needs_bounds = bool(
        model.unit_stutter_rate
        or (
            getattr(model, "pcr_stutter_mode", "independent") == "cycle_branching"
            and getattr(model, "pcr_slip_rate_per_cycle", 0.0)
        )
        or (
            model.chimera_mode == "unit_boundary"
            and model.chimera_rate
            and len(prep.amplicon_sequences) >= 2
        )
    )
    unit_bounds = (
        vntr_unit_bounds(prep.haplotype_sequences, prep.amplicon_sequences, config or {})
        if needs_bounds
        else ()
    )
    canonical_repeats = (
        {s.upper() for s in (config or {}).get("repeats", {}).values()}
        if model.unit_stutter_skip_noncanonical and (config or {}).get("repeats")
        else None
    )
    if isinstance(sequencer, EmpiricalSequencer):
        stream = iter_amplicon_molecules(
            prep.amplicon_sequences,
            prep.allele_coverages,
            model,
            random.Random(seed),
            offtarget_sources=offtarget_sources,
            unit_bounds=unit_bounds,
            canonical_repeats=canonical_repeats,
        )
        return simulate_molecule_reads(
            stream, sequencer, work_dir, out_fastq, truth_tsv, base, seed
        )
    molecules = build_amplicon_molecules(
        prep.amplicon_sequences,
        prep.allele_coverages,
        model,
        random.Random(seed),
        offtarget_sources=offtarget_sources,
        unit_bounds=unit_bounds,
        canonical_repeats=canonical_repeats,
    )
    logging.info("Truth-tracked amplicon simulation: %d molecules", len(molecules))
    return simulate_molecule_reads(molecules, sequencer, work_dir, out_fastq, truth_tsv, base, seed)
