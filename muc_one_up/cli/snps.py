"""
SNP integration functions for MucOneUp CLI.

Single Responsibility: Integrate SNPs from files or generate random SNPs.
DRY: Unified SNP integration for both dual and single mutation modes.
"""

import logging
from typing import Any

from ..exceptions import SNPIntegrationError, ValidationError
from ..snp_integrator import (
    apply_snps_to_sequences,
    build_rs4072037_spec_entries,
    generate_random_snps,
    get_vntr_boundaries,
    parse_flanking_snps,
    parse_snp_file,
    reserved_flanking_positions,
    resolve_flanking_snps,
    write_snps_to_file,
)
from ..type_defs import HaplotypeResult


def _resolve_cli_flanking_snps(
    args: Any,
    config: dict[str, Any],
    results: list[HaplotypeResult],
    current_sequences: list[str],
) -> tuple[list[dict[str, Any]], set[tuple[int, int]]]:
    """Resolve rs4072037 genotype and --flanking-snps into SNPs and reserved coordinates."""
    raw_rs = getattr(args, "rs4072037_genotype", None)
    rs_genotype: str | None = raw_rs if isinstance(raw_rs, str) and raw_rs.strip() else None

    raw_flank = getattr(args, "flanking_snps", None)
    flanking_specs: list[str] | str | None
    if isinstance(raw_flank, (list, tuple)) and len(raw_flank) > 0:
        flanking_specs = [str(item) for item in raw_flank]
    elif isinstance(raw_flank, str) and raw_flank.strip():
        flanking_specs = raw_flank
    else:
        flanking_specs = None

    if rs_genotype is None and flanking_specs is None:
        return [], set()

    vntr_bounds = get_vntr_boundaries(results, config)
    specs: list[dict[str, Any]] = []

    if rs_genotype is not None:
        try:
            specs.extend(build_rs4072037_spec_entries(rs_genotype, len(current_sequences)))
        except ValueError as e:
            raise ValidationError(str(e)) from e

    if flanking_specs is not None:
        try:
            specs.extend(parse_flanking_snps(flanking_specs))
        except ValueError as e:
            raise ValidationError(str(e)) from e

    try:
        resolved = resolve_flanking_snps(
            specs, current_sequences, config, vntr_boundaries=vntr_bounds
        )
        reserved = reserved_flanking_positions(
            specs, current_sequences, config, vntr_boundaries=vntr_bounds
        )
        return resolved, reserved
    except ValueError as e:
        raise SNPIntegrationError(f"Failed to resolve flanking SNPs: {e}") from e


def integrate_snps_unified(
    args,
    config,
    results: list[HaplotypeResult],
    skip_reference_check: bool = False,
    rng: Any = None,
    predefined_snps: list[dict[str, Any]] | None = None,
) -> tuple[list[HaplotypeResult], dict]:
    """
    Unified SNP integration function - eliminates duplication.

    Single Responsibility: SNP integration (file-based, flanking, or random).
    DRY: Used for both dual and single mutation modes.

    Args:
        args: Parsed command-line arguments
        config: Configuration dictionary
        results: List of HaplotypeResult objects
        skip_reference_check: Skip reference base validation (for mutated sequences)
        rng: Optional random number generator for reproducible SNP generation
        predefined_snps: Pre-translated or pre-parsed SNPs to apply directly

    Returns:
        Tuple of (modified_results, applied_snp_info)

    Raises:
        SNPIntegrationError: If SNP parsing or application fails
        ValidationError: If required SNP parameters are missing
    """
    applied_snp_info: dict[int, list[dict[str, Any]]] = {}
    snps_from_source: list[dict[str, Any]] = []
    generated_snp_list_for_output = []

    current_sequences = [hr.sequence for hr in results]

    # Check for SNP integration options
    if predefined_snps is not None:
        snps_from_source = predefined_snps
    else:
        flanking_snp_list, reserved_positions = _resolve_cli_flanking_snps(
            args, config, results, current_sequences
        )

        if args.snp_input_file:
            try:
                snps_from_source = parse_snp_file(args.snp_input_file)
                logging.info(f"Read {len(snps_from_source)} SNPs from {args.snp_input_file}")
            except Exception as e:
                raise SNPIntegrationError(
                    f"Failed to parse SNP input file {args.snp_input_file}: {e}"
                ) from e
            if reserved_positions:
                collisions = sorted(
                    {
                        (s["haplotype"], s["position"])
                        for s in snps_from_source
                        if (s["haplotype"], s["position"]) in reserved_positions
                    }
                )
                if collisions:
                    raise ValidationError(
                        f"SNPs in {args.snp_input_file} collide with --flanking-snps / "
                        f"--rs4072037-genotype positions: {collisions}"
                    )

        elif args.random_snps:
            # Validate required parameters
            if not args.random_snp_density:
                raise ValidationError("--random-snp-density is required when --random-snps is used")
            if not args.random_snp_output_file:
                raise ValidationError(
                    "--random-snp-output-file is required when --random-snps is used"
                )

            # Get VNTR boundaries if region filtering is used
            vntr_bounds = get_vntr_boundaries(results, config)

            # Generate random SNPs
            generated_snp_list_for_output = generate_random_snps(
                current_sequences,
                args.random_snp_density,
                args.random_snp_region,
                args.random_snp_haplotypes,
                vntr_bounds,
                rng=rng,
            )
            if reserved_positions:
                generated_snp_list_for_output = [
                    s
                    for s in generated_snp_list_for_output
                    if (s["haplotype"], s["position"]) not in reserved_positions
                ]
            snps_from_source = list(generated_snp_list_for_output)
            logging.info(f"Generated {len(snps_from_source)} random SNPs")

            # Write random SNPs to output file
            try:
                write_snps_to_file(generated_snp_list_for_output, args.random_snp_output_file)
                logging.info(
                    f"Wrote {len(generated_snp_list_for_output)} SNPs to {args.random_snp_output_file}"
                )
            except Exception as e:
                raise SNPIntegrationError(
                    f"Failed to write generated SNP file {args.random_snp_output_file}: {e}"
                ) from e

        if flanking_snp_list:
            snps_from_source = [*snps_from_source, *flanking_snp_list]

    # Apply SNPs if we have any from any source
    if snps_from_source:
        modified_sequences, applied_snp_info = apply_snps_to_sequences(
            current_sequences, snps_from_source, skip_reference_check=skip_reference_check
        )

        # Replace original sequences with modified ones
        for i, hr in enumerate(results):
            results[i] = HaplotypeResult(
                modified_sequences[i], hr.chain, _repeat_lengths=hr._repeat_lengths
            )

        logging.info(f"Applied {sum(len(v) for v in applied_snp_info.values())} SNPs to sequences")

    return results, applied_snp_info
