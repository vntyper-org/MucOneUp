#!/usr/bin/env python3
"""
snp_integrator.py

This module handles the integration of Single Nucleotide Polymorphisms
into simulated haplotype sequences. It supports:

    - Reading SNPs from a specified file in TSV format
    - Randomly generating SNPs based on user-defined parameters
    - Applying SNPs to sequences while validating reference bases
    - Tracking successfully applied SNPs for reporting

The SNP file format is TSV with the following columns:
    - haplotype_index (1-based): Haplotype index (>= 1)
    - position (0-based): Position in the haplotype sequence
    - ref_base: Expected reference base at position (used for validation)
    - alt_base: Alternative base to introduce
"""

import logging
import random as _random_module
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .simulation_statistics import get_haplotype_vntr_bounds
from .type_defs import HaplotypeResult

# Valid DNA bases for SNP generation
DNA_BASES = ["A", "C", "G", "T"]

# Ground-truth Exon-2 rs4072037 coordinates (left[-37], TTAC[G]GGTT)
RS4072037_OFFSET_BP = -37
RS4072037_REF_BASE = "G"
RS4072037_VALID_GENOTYPES = frozenset({"G/G", "G/A", "A/G", "A/A"})


def parse_snp_file(filepath: str) -> list[dict[str, Any]]:
    """
    Parse a tab-separated SNP file and return a list of SNP definitions.

    The file format should have the following columns:
    - haplotype_index (1-based): Haplotype index (>= 1)
    - position (0-based): Position in the haplotype sequence
    - ref_base: Expected reference base at position
    - alt_base: Alternative base to introduce

    Lines starting with # are treated as comments and ignored.

    Args:
        filepath (str): Path to the SNP definition file

    Returns:
        List[Dict[str, Any]]: List of SNP definitions as dictionaries

    Raises:
        ValueError: If the file format is invalid or contains invalid values
    """
    snps = []

    try:
        with Path(filepath).open() as f:
            for line_num, line in enumerate(f, 1):
                # Skip comments or empty lines
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                # Parse TSV fields
                fields = line.split("\t")
                if len(fields) != 4:
                    raise ValueError(
                        f"Line {line_num}: Expected 4 tab-separated fields, found {len(fields)}"
                    )

                # Validate and extract fields
                try:
                    hap_idx = int(fields[0])
                    if hap_idx < 1:
                        raise ValueError(
                            f"Line {line_num}: Haplotype index must be at least 1, found {hap_idx}"
                        )

                    position = int(fields[1])
                    if position < 0:
                        raise ValueError(
                            f"Line {line_num}: Position must be a non-negative "
                            f"integer, found {position}"
                        )

                    ref_base = fields[2].upper()
                    if ref_base not in DNA_BASES:
                        raise ValueError(
                            f"Line {line_num}: Reference base must be one of "
                            f"{DNA_BASES}, found {ref_base}"
                        )

                    alt_base = fields[3].upper()
                    if alt_base not in DNA_BASES:
                        raise ValueError(
                            f"Line {line_num}: Alternative base must be one of "
                            f"{DNA_BASES}, found {alt_base}"
                        )

                    if ref_base == alt_base:
                        logging.warning(
                            f"Line {line_num}: Reference and alternative bases "
                            f"are identical ({ref_base})"
                        )

                except ValueError as e:
                    # Re-raise with more context
                    raise ValueError(f"Error parsing line {line_num}: {e}") from e

                # Add validated SNP definition
                snps.append(
                    {
                        "haplotype": hap_idx,
                        "position": position,
                        "ref_base": ref_base,
                        "alt_base": alt_base,
                    }
                )

        if not snps:
            logging.warning(f"No valid SNPs found in {filepath}")
        return snps

    except FileNotFoundError as e:
        raise ValueError(f"SNP file not found: {filepath}") from e
    except Exception as e:
        raise ValueError(f"Error reading SNP file {filepath}: {e!s}") from e


def get_vntr_boundaries(
    simulation_results: list[HaplotypeResult], config: dict
) -> list[dict[str, int]]:
    """Calculate the boundaries of the VNTR region within each haplotype sequence.

    Args:
        simulation_results: List of HaplotypeResult objects.
        config (dict): Configuration dictionary with constants

    Returns:
        List[Dict[str, int]]: List of dictionaries with 'start' and 'end' positions of VNTR regions
    """
    boundaries = []
    for hr in simulation_results:
        start, end = get_haplotype_vntr_bounds(
            hr.sequence,
            config,
            chain=hr.chain,
            repeat_lengths=getattr(hr, "_repeat_lengths", None),
        )
        boundaries.append({"start": start, "end": end})
    return boundaries


def generate_random_snps(
    sequences: list[str],
    density_per_kb: float,
    region: str = "all",
    target_haplotypes: str = "all",
    vntr_boundaries: list[dict[str, int]] | None = None,
    rng: _random_module.Random | None = None,
) -> list[dict[str, Any]]:
    """
    Generate random SNPs based on specified parameters.

    Args:
        sequences (List[str]): List of haplotype sequences
        density_per_kb (float): Target density of SNPs per 1000 bp
        region (str, optional): Region to apply SNPs to: "all", "constants_only", or "vntr_only"
        target_haplotypes (str, optional): Which haplotypes to target: "all", "1", or "2"
        vntr_boundaries (List[Dict[str, int]], optional): Boundaries of VNTR regions

    Returns:
        List[Dict[str, any]]: List of randomly generated SNP definitions
    """
    if not sequences:
        return []

    # Validate region parameter
    if region not in ["all", "constants_only", "vntr_only"]:
        raise ValueError(
            f"Invalid region parameter: {region}. Must be 'all', 'constants_only', or 'vntr_only'"
        )

    # Determine target haplotypes (0-based indices)
    target_hap_indices = []
    if target_haplotypes == "all":
        target_hap_indices = list(range(len(sequences)))
    elif target_haplotypes == "1":
        target_hap_indices = [0]
    elif target_haplotypes == "2" and len(sequences) > 1:
        target_hap_indices = [1]
    else:
        raise ValueError(
            f"Invalid target_haplotypes parameter: {target_haplotypes}. Must be 'all', '1', or '2'"
        )

    # Calculate target rate per base
    rate_per_base = density_per_kb / 1000.0

    # Generate SNPs for each target haplotype
    all_snps = []

    for hap_idx in target_hap_indices:
        if hap_idx >= len(sequences):
            continue

        sequence = sequences[hap_idx]
        seq_length = len(sequence)

        # Determine target regions based on region parameter
        valid_positions: Sequence[int] = range(seq_length)

        if region != "all" and vntr_boundaries and hap_idx < len(vntr_boundaries):
            boundaries = vntr_boundaries[hap_idx]
            vntr_start = boundaries["start"]
            vntr_end = boundaries["end"]

            if region == "constants_only":
                # Keep only positions in constant regions
                valid_positions = [*range(vntr_start), *range(vntr_end, seq_length)]
            elif region == "vntr_only":
                # Keep only positions in VNTR region
                valid_positions = range(vntr_start, vntr_end)

        _rng = rng if rng is not None else _random_module
        # Stochastic rounding keeps the expected count unbiased (int() floors low densities to 0)
        expected = len(valid_positions) * rate_per_base
        target_count = int(expected) + (_rng.random() < expected % 1)
        logging.debug(
            f"Target SNP count for haplotype {hap_idx + 1}: {target_count} "
            f"(rate: {rate_per_base}, region: {region})"
        )

        if target_count <= 0:
            continue

        # Generate unique random positions
        if target_count >= len(valid_positions):
            # If target count exceeds available positions, use all positions
            positions = list(valid_positions)
            logging.warning(
                f"Requested SNP count ({target_count}) exceeds available "
                f"positions ({len(valid_positions)})"
            )
        else:
            # Sample without replacement
            positions = _rng.sample(valid_positions, target_count)

        # Create SNP definitions
        for pos in positions:
            ref_base = sequence[pos].upper()

            # Skip if reference is not a standard base
            if ref_base not in DNA_BASES:
                continue

            # Choose a random alternative base different from reference
            alt_bases = [b for b in DNA_BASES if b != ref_base]
            alt_base = _rng.choice(alt_bases)

            all_snps.append(
                {
                    "haplotype": hap_idx + 1,  # Convert to 1-based for output
                    "position": pos,
                    "ref_base": ref_base,
                    "alt_base": alt_base,
                }
            )

    return all_snps


def apply_snps_to_sequences(
    haplotype_sequences: list[str],
    snps_to_apply: list[dict[str, Any]],
    skip_reference_check: bool = False,
) -> tuple[list[str], dict[int, list[dict[str, Any]]]]:
    """
    Apply a list of SNPs to the haplotype sequences.

    Args:
        haplotype_sequences (List[str]): Original haplotype sequences
        snps_to_apply (List[Dict[str, any]]): List of SNP definitions to apply
        skip_reference_check (bool): If True, skip checking if reference base matches
                                    (useful for mutated sequences where positions or bases
                                    may have changed)

    Returns:
        Tuple[List[str], Dict[int, List[Dict[str, Any]]]]:
            - Modified sequences
            - Dictionary mapping haplotype index (0-based) to successfully applied SNPs
    """
    if not haplotype_sequences or not snps_to_apply:
        return haplotype_sequences, {i: [] for i in range(len(haplotype_sequences))}

    # Convert sequences to lists for modification
    mutable_sequences = [list(seq) for seq in haplotype_sequences]

    # Track successfully applied SNPs
    applied_snps: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(haplotype_sequences))}

    # Apply each SNP
    for snp in snps_to_apply:
        # Convert 1-based haplotype index to 0-based
        hap_idx = snp["haplotype"] - 1

        # Validate haplotype index
        if hap_idx < 0 or hap_idx >= len(mutable_sequences):
            logging.warning(
                f"SNP specifies invalid haplotype index {snp['haplotype']} (0-based: {hap_idx})"
            )
            continue

        sequence = mutable_sequences[hap_idx]
        position = snp["position"]

        # Validate position
        if position < 0 or position >= len(sequence):
            logging.warning(
                f"SNP position {position} out of bounds for haplotype "
                f"{hap_idx + 1} (length: {len(sequence)})"
            )
            continue

        # Get reference base information
        actual_ref = sequence[position].upper()
        expected_ref = snp["ref_base"].upper()

        # Validate reference base (unless skip_reference_check is True)
        if not skip_reference_check and actual_ref != expected_ref:
            logging.warning(
                f"Reference base mismatch at position {position} in haplotype "
                f"{hap_idx + 1}: expected '{expected_ref}', found '{actual_ref}'"
            )
            continue

        # Apply the SNP
        sequence[position] = snp["alt_base"]

        # Record successful application
        applied_snps[hap_idx].append(snp)
        logging.debug(
            f"Applied SNP at position {position} in haplotype {hap_idx + 1}: "
            f"{expected_ref} -> {snp['alt_base']}"
        )

    # Convert lists back to strings
    modified_sequences = ["".join(seq) for seq in mutable_sequences]

    return modified_sequences, applied_snps


def write_snps_to_file(snps: list[dict[str, Any]], filepath: str) -> None:
    """
    Write a list of SNPs to a file in the standard TSV format.

    Args:
        snps (List[Dict[str, any]]): List of SNP definitions
        filepath (str): Output file path

    Raises:
        IOError: If file cannot be written
    """
    try:
        with Path(filepath).open("w") as f:
            f.write("# MucOneUp SNP File\n")
            f.write(
                "# Columns: haplotype_index (1-based)\tposition (0-based)\tref_base\talt_base\n"
            )

            for snp in snps:
                f.write(
                    f"{snp['haplotype']}\t{snp['position']}\t{snp['ref_base']}\t{snp['alt_base']}\n"
                )

        logging.info(f"Wrote {len(snps)} SNPs to {filepath}")
    except Exception as e:
        raise OSError(f"Failed to write SNP file {filepath}: {e!s}") from e


def parse_rs4072037_genotype(genotype: str) -> tuple[str, str]:
    """Validate and parse a phased rs4072037 genotype string (e.g. 'G/A').

    Returns:
        Tuple of ``(haplotype_1_allele, haplotype_2_allele)``.

    Raises:
        ValueError: If ``genotype`` is not one of G/G, G/A, A/G, A/A.
    """
    if not isinstance(genotype, str):
        raise ValueError(f"Invalid rs4072037 genotype: {genotype!r}")
    normalized = genotype.strip().upper()
    if normalized not in RS4072037_VALID_GENOTYPES:
        raise ValueError(
            f"Invalid rs4072037 genotype '{genotype}'. Expected one of: G/G, G/A, A/G, A/A."
        )
    allele1, allele2 = normalized.split("/", 1)
    return allele1, allele2


def parse_flanking_snps(specs: Sequence[str] | str) -> list[dict[str, Any]]:
    """Parse configurable 5'/3' flanking SNP specifications.

    Format: ``hap:side:pos:base`` (repeatable or comma-separated), where:
      - ``hap``: 1-based haplotype index (>= 1)
      - ``side``: ``left`` (5' flank) or ``right`` (3' flank)
      - ``pos``: offset within the flank. On ``left``, negative values index
        upstream from VNTR start (e.g. ``-37`` -> ``left[-37]``) and non-negative
        values are 0-based indices into ``left``. On ``right``, values are 0-based
        indices from VNTR end (e.g. ``15`` -> ``right[15]``).
      - ``base``: target nucleotide (A, C, G, or T)
    """
    raw_items = [specs] if isinstance(specs, str) else list(specs)
    if not raw_items:
        return []

    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Flanking SNP specification cannot be empty")
        for raw_token in item.split(","):
            token = raw_token.strip()
            if not token:
                raise ValueError(f"Empty token in flanking SNP specification: '{item}'")
            parts = token.split(":")
            if len(parts) != 4:
                raise ValueError(
                    f"Invalid flanking SNP '{token}': expected 'hap:side:pos:base' "
                    f"(e.g. '1:left:-37:A' or '2:right:15:T')"
                )
            hap_str, side_str, pos_str, base_str = (p.strip() for p in parts)
            try:
                hap_idx = int(hap_str)
            except ValueError as e:
                raise ValueError(
                    f"Invalid haplotype index '{hap_str}' in flanking SNP '{token}'"
                ) from e
            if hap_idx < 1:
                raise ValueError(
                    f"Haplotype index must be >= 1 in flanking SNP '{token}', got {hap_idx}"
                )

            side = side_str.lower()
            if side not in ("left", "right"):
                raise ValueError(
                    f"Invalid flank side '{side_str}' in flanking SNP '{token}': "
                    f"expected 'left' or 'right'"
                )

            try:
                pos_offset = int(pos_str)
            except ValueError as e:
                raise ValueError(f"Invalid position '{pos_str}' in flanking SNP '{token}'") from e
            if side == "right" and pos_offset < 0:
                raise ValueError(
                    f"Right flanking SNP position must be >= 0 (0-based from VNTR end), "
                    f"got {pos_offset} in '{token}'"
                )

            base = base_str.upper()
            if base not in DNA_BASES:
                raise ValueError(
                    f"Invalid base '{base_str}' in flanking SNP '{token}': expected one of {DNA_BASES}"
                )

            parsed.append(
                {
                    "haplotype": hap_idx,
                    "side": side,
                    "position_offset": pos_offset,
                    "alt_base": base,
                }
            )
    return parsed


def _extract_assembly_constants(config: dict[str, Any]) -> dict[str, str]:
    """Return ``{'left': ..., 'right': ...}`` for the configured reference assembly."""
    ref_assembly = config.get("reference_assembly", "hg38")
    constants = config.get("constants", {})
    if isinstance(constants, dict):
        if ref_assembly in constants and isinstance(constants[ref_assembly], dict):
            asm_const = constants[ref_assembly]
            return {
                "left": str(asm_const.get("left", "") or ""),
                "right": str(asm_const.get("right", "") or ""),
            }
        if "left" in constants or "right" in constants:
            return {
                "left": str(constants.get("left", "") or ""),
                "right": str(constants.get("right", "") or ""),
            }
    return {"left": "", "right": ""}


def _resolve_flanking_spec_position(
    spec: dict[str, Any],
    sequences: Sequence[str],
    left_len: int,
    right_len: int,
    vntr_boundaries: list[dict[str, int]] | None,
) -> tuple[int, int, str, str]:
    """Validate one flanking spec against sequences and return ``(hap, abs_pos, actual_ref, alt_base)``."""
    hap = int(spec["haplotype"])
    if hap < 1 or hap > len(sequences):
        raise ValueError(f"Flanking SNP haplotype {hap} out of range (1..{len(sequences)})")
    seq = sequences[hap - 1]

    if vntr_boundaries is not None and hap - 1 < len(vntr_boundaries):
        vntr_start = vntr_boundaries[hap - 1]["start"]
        vntr_end = vntr_boundaries[hap - 1]["end"]
    else:
        if len(seq) < left_len:
            raise ValueError(
                f"Flanking SNP on haplotype {hap} out of bounds: sequence length "
                f"{len(seq)} is shorter than left flank length {left_len}"
            )
        vntr_start = left_len
        vntr_end = len(seq) - right_len if len(seq) >= left_len + right_len else len(seq)

    side = str(spec["side"]).lower()
    offset = int(spec["position_offset"])
    alt_base = str(spec["alt_base"]).upper()

    if side == "left":
        if vntr_start <= 0:
            raise ValueError(
                f"Cannot apply left flanking SNP on haplotype {hap}: left flank is empty"
            )
        if offset < -vntr_start or offset >= vntr_start:
            raise ValueError(
                f"Left flanking SNP offset {offset} out of bounds for left flank length "
                f"{vntr_start} on haplotype {hap}"
            )
        abs_pos = (vntr_start + offset) if offset < 0 else offset
    elif side == "right":
        right_avail = len(seq) - vntr_end
        if right_avail <= 0:
            raise ValueError(
                f"Cannot apply right flanking SNP on haplotype {hap}: right flank is absent"
            )
        if offset < 0 or offset >= right_avail:
            raise ValueError(
                f"Right flanking SNP offset {offset} out of bounds for right flank length "
                f"{right_avail} on haplotype {hap}"
            )
        abs_pos = vntr_end + offset
    else:
        raise ValueError(f"Invalid flank side '{side}'; expected 'left' or 'right'")

    if abs_pos < 0 or abs_pos >= len(seq):
        raise ValueError(
            f"Flanking SNP position {abs_pos} out of bounds for haplotype {hap} "
            f"(sequence length {len(seq)})"
        )

    actual_ref = seq[abs_pos].upper()
    expected_ref = spec.get("expected_ref")
    if expected_ref is not None and actual_ref != str(expected_ref).upper():
        raise ValueError(
            f"Reference base mismatch for flanking SNP at haplotype {hap} position "
            f"{abs_pos} ({side}:{offset}): expected '{expected_ref}', found '{actual_ref}'"
        )

    return hap, abs_pos, actual_ref, alt_base


def build_rs4072037_spec_entries(genotype: str, num_haplotypes: int) -> list[dict[str, Any]]:
    """Build cis-phased rs4072037 flanking-SNP spec entries for haplotypes 1 and 2."""
    allele1, allele2 = parse_rs4072037_genotype(genotype)
    if num_haplotypes < 2:
        raise ValueError(
            f"--rs4072037-genotype '{genotype}' requires at least 2 haplotypes, got {num_haplotypes}"
        )
    return [
        {
            "haplotype": hap_idx,
            "side": "left",
            "position_offset": RS4072037_OFFSET_BP,
            "alt_base": allele,
            "expected_ref": RS4072037_REF_BASE,
            "source": "rs4072037",
        }
        for hap_idx, allele in ((1, allele1), (2, allele2))
    ]


def reserved_flanking_positions(
    flanking_specs: Sequence[dict[str, Any]],
    sequences: Sequence[str],
    config: dict[str, Any],
    vntr_boundaries: list[dict[str, int]] | None = None,
) -> set[tuple[int, int]]:
    """Return ``(haplotype, position)`` pairs reserved by flanking SNP specs (including ref alleles)."""
    if not flanking_specs:
        return set()
    asm_const = _extract_assembly_constants(config)
    left_len = len(asm_const["left"])
    right_len = len(asm_const["right"])
    reserved: set[tuple[int, int]] = set()
    for spec in flanking_specs:
        hap, abs_pos, _, _ = _resolve_flanking_spec_position(
            spec, sequences, left_len, right_len, vntr_boundaries
        )
        reserved.add((hap, abs_pos))
    return reserved


def resolve_flanking_snps(
    flanking_specs: Sequence[dict[str, Any]],
    sequences: Sequence[str],
    config: dict[str, Any],
    vntr_boundaries: list[dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve parsed flanking SNP specs into absolute 0-based haplotype SNP dicts.

    Validates coordinates, checks optional expected reference bases (such as
    ``G`` at rs4072037), rejects conflicting bases at the same position, and
    skips no-op alleles matching the reference base.
    """
    if not flanking_specs:
        return []

    asm_const = _extract_assembly_constants(config)
    left_len = len(asm_const["left"])
    right_len = len(asm_const["right"])

    resolved: list[dict[str, Any]] = []
    seen_targets: dict[tuple[int, int], str] = {}

    for spec in flanking_specs:
        hap, abs_pos, actual_ref, alt_base = _resolve_flanking_spec_position(
            spec, sequences, left_len, right_len, vntr_boundaries
        )
        side = str(spec["side"]).lower()
        offset = int(spec["position_offset"])

        key = (hap, abs_pos)
        if key in seen_targets:
            if seen_targets[key] != alt_base:
                raise ValueError(
                    f"Conflicting flanking SNPs at haplotype {hap} position {abs_pos}: "
                    f"'{seen_targets[key]}' vs '{alt_base}'"
                )
            continue
        seen_targets[key] = alt_base

        if actual_ref == alt_base:
            if spec.get("source") == "rs4072037":
                logging.debug(
                    "rs4072037 on haplotype %d matches reference base '%s'; no change.",
                    hap,
                    actual_ref,
                )
            else:
                logging.warning(
                    "Flanking SNP at haplotype %d (%s:%d) matches reference base '%s'; skipping.",
                    hap,
                    side,
                    offset,
                    actual_ref,
                )
            continue

        resolved.append(
            {
                "haplotype": hap,
                "position": abs_pos,
                "ref_base": actual_ref,
                "alt_base": alt_base,
            }
        )

    return resolved


def build_rs4072037_snps(
    genotype: str,
    sequences: Sequence[str],
    config: dict[str, Any],
    vntr_boundaries: list[dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build cis-phased rs4072037 SNP definitions for haplotypes 1 and 2.

    ``rs4072037`` lies at ``-37 bp`` upstream of VNTR start (``left[-37]``,
    ``TTAC[G]GGTT``; ``G`` = major/``34_aa``, ``A`` = minor/``43_aa``).
    Haplotype 1 receives the first genotype allele; haplotype 2 receives the
    second genotype allele. Only alleles differing from ``'G'`` produce a SNP
    mutation.
    """
    specs = build_rs4072037_spec_entries(genotype, len(sequences))
    return resolve_flanking_snps(specs, sequences, config, vntr_boundaries=vntr_boundaries)


def integrate_flanking_snps(
    haplotype_sequences: list[str],
    config: dict[str, Any],
    *,
    rs4072037_genotype: str | None = None,
    flanking_snps: Sequence[str] | str | None = None,
    vntr_boundaries: list[dict[str, int]] | None = None,
) -> tuple[list[str], dict[int, list[dict[str, Any]]]]:
    """Resolve and apply cis-phased rs4072037 and/or flanking SNPs to haplotype sequences."""
    all_specs: list[dict[str, Any]] = []
    if rs4072037_genotype is not None:
        all_specs.extend(build_rs4072037_spec_entries(rs4072037_genotype, len(haplotype_sequences)))
    if flanking_snps:
        all_specs.extend(parse_flanking_snps(flanking_snps))

    resolved = resolve_flanking_snps(
        all_specs, haplotype_sequences, config, vntr_boundaries=vntr_boundaries
    )
    return apply_snps_to_sequences(haplotype_sequences, resolved)
