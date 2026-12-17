"""Simulate command -- generate MUC1 VNTR diploid haplotypes."""

from __future__ import annotations

import copy
import logging
import random
from contextlib import nullcontext
from pathlib import Path

import click

from ...config_fingerprint import compute_config_fingerprint
from .._common import require_config
from ..config import (
    determine_simulation_mode,
    process_mutation_config,
    setup_configuration,
)
from ..error_handling import cli_error_handler
from ..options import SimulationOptions
from ..orchestration import run_single_simulation_iteration


@click.command()
@click.option(
    "--out-base",
    default="muc1_simulated",
    show_default=True,
    help="Base name for output files.",
)
@click.option(
    "--out-dir",
    default=".",
    show_default=True,
    type=click.Path(file_okay=False),
    help="Output folder.",
)
@click.option(
    "--num-haplotypes",
    default=2,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of haplotypes to simulate.",
)
@click.option(
    "--seed",
    type=int,
    help="Random seed for reproducibility.",
)
@click.option(
    "--reference-assembly",
    type=click.Choice(["hg19", "hg38"]),
    help="Reference assembly (overrides config).",
)
@click.option(
    "--output-structure",
    is_flag=True,
    help="Write VNTR structure file.",
)
# Length Options
@click.option(
    "--fixed-lengths",
    multiple=True,
    type=str,
    help="Fixed VNTR lengths or ranges (e.g., '60' or '20-40').",
)
@click.option(
    "--input-structure",
    type=click.Path(exists=True, dir_okay=False),
    help="Predefined VNTR structure file.",
)
@click.option(
    "--simulate-series",
    type=click.IntRange(min=1),
    help="Series step size for fixed-length ranges.",
)
# Mutation Options
@click.option(
    "--mutation-name",
    help="Mutation name (e.g., 'dupC'). Use 'normal,dupC' for dual output (normal + mutated).",
)
@click.option(
    "--mutation-targets",
    multiple=True,
    help="Mutation targets as 'hap_idx,rep_idx' pairs (1-based).",
)
@click.option(
    "--sweep-mutation-positions",
    default=None,
    type=str,
    help=(
        "Sweep mutation across repeat positions on a constant VNTR template: "
        "'auto' (spans MUC1-fs tertiles and exploratory 780 aa boundary), "
        "'auto:N' (N positions), or comma-separated 1-based repeat indices "
        "(optional '<hap>:' prefix, e.g. '2:10,20,30'). Requires --mutation-name."
    ),
)
@click.option(
    "--extended-probabilities",
    is_flag=True,
    default=False,
    help=(
        "Opt in to config['probabilities_extended'] (including rare repeats aH/bJ) "
        "instead of canonical config['probabilities']."
    ),
)
# SNP Options
@click.option(
    "--snp-input-file",
    type=click.Path(exists=True, dir_okay=False),
    help="TSV file with predefined SNPs.",
)
@click.option(
    "--random-snps",
    is_flag=True,
    help="Enable random SNP generation.",
)
@click.option(
    "--random-snp-density",
    type=float,
    help="SNP density per 1000 bp.",
)
@click.option(
    "--random-snp-output-file",
    type=str,
    help="Output file for random SNPs.",
)
@click.option(
    "--random-snp-region",
    type=click.Choice(["all", "constants_only", "vntr_only"]),
    default="constants_only",
    show_default=True,
    help="Region for random SNPs.",
)
@click.option(
    "--random-snp-haplotypes",
    type=click.Choice(["all", "1", "2"]),
    default="all",
    show_default=True,
    help="Haplotypes for random SNPs.",
)
@click.option(
    "--rs4072037-genotype",
    type=click.Choice(["G/G", "G/A", "A/G", "A/A"], case_sensitive=False),
    default=None,
    help=(
        "Cis-phased rs4072037 genotype at -37 bp upstream of VNTR start (left[-37]): "
        "G (34_aa ref) or A (43_aa alt), applied to haplotype 1 / haplotype 2."
    ),
)
@click.option(
    "--flanking-snps",
    multiple=True,
    type=str,
    help=(
        "Configurable 5'/3' Exon-2 flanking SNPs in 'hap:side:pos:base' format "
        "(e.g. '1:left:-37:A' or '2:right:15:T'; repeatable or comma-separated)."
    ),
)
@click.option(
    "--track-read-source",
    is_flag=True,
    default=False,
    help=(
        "Record read source tracking data in simulation_stats.json for "
        "'reads ... --track-read-source'."
    ),
)
@click.pass_context
@cli_error_handler
def simulate(ctx, **kwargs):
    """Generate MUC1 VNTR diploid haplotypes.

    \b
    Generates haplotype FASTA files only. For read simulation,
    pipe output to 'reads' commands (e.g., reads illumina).

    \b
    Output:
      - {out_base}.{iteration}.simulated.fa (haplotype sequences)
      - {out_base}.{iteration}.vntr_structure.txt (if --output-structure)
      - {out_base}.{iteration}.simulation_stats.json (statistics)

    \b
    Example:
      muconeup --config config.json simulate --out-base output
    """
    # Validate config is provided
    require_config(ctx)

    # Convert Click kwargs to typed options (replaces _make_args_namespace)
    args = SimulationOptions.from_click_kwargs(ctx.obj["config_path"], kwargs)

    # Delegate to existing orchestration (SOLID - Dependency Inversion)
    config, out_dir, out_base = setup_configuration(args)

    from ...config import with_extended_probabilities

    use_extended = bool(args.extended_probabilities or config.get("use_extended_probabilities"))
    config = with_extended_probabilities(config, enabled=use_extended)

    if args.rs4072037_genotype is not None:
        from ...exceptions import ValidationError
        from ...snp_integrator import parse_rs4072037_genotype

        try:
            parse_rs4072037_genotype(args.rs4072037_genotype)
        except ValueError as e:
            raise ValidationError(str(e)) from e
        if not args.input_structure and args.num_haplotypes < 2:
            raise ValidationError("--rs4072037-genotype requires at least 2 haplotypes (diploid)")

    if args.flanking_snps:
        from ...exceptions import ValidationError
        from ...snp_integrator import parse_flanking_snps

        try:
            parse_flanking_snps(args.flanking_snps)
        except ValueError as e:
            raise ValidationError(str(e)) from e

    rng = random.Random(args.seed) if args.seed is not None else None
    simulation_configs, predefined_chains, structure_mutation_info = determine_simulation_mode(
        args, config, rng=rng
    )
    dual_mutation_mode, mutation_pair, _ = process_mutation_config(args, structure_mutation_info)
    config_fingerprint = compute_config_fingerprint(config)  # config is fixed across iterations

    if args.sweep_mutation_positions:
        import json

        from ...analysis.frameshift import EXPLORATORY_PROGNOSIS_NOTE
        from ...simulation_statistics import read_statistics_report
        from ...type_defs import HaplotypeResult, RepeatUnit
        from ..config import numbered_filename
        from ..haplotypes import generate_haplotypes
        from ..mutations import resolve_sweep_mutation_positions

        mut_name = (
            mutation_pair[1] if (dual_mutation_mode and mutation_pair) else args.mutation_name
        )
        assert mut_name is not None
        sweep_entries: list[dict] = []
        sim_index = 0
        for fixed_conf in simulation_configs:
            base_results = generate_haplotypes(args, config, fixed_conf, predefined_chains, rng=rng)
            targets = resolve_sweep_mutation_positions(
                args.sweep_mutation_positions, base_results, config, mut_name
            )
            for target in targets:
                sim_index += 1
                iteration_args = copy.copy(args)
                iteration_args.mutation_targets = [
                    f"{target.haplotype_index},{target.repeat_index}"
                ]
                snp_out_file = getattr(args, "random_snp_output_file", None)
                if snp_out_file:
                    p = Path(snp_out_file)
                    iteration_args.random_snp_output_file = str(
                        p.parent / f"{p.stem}.{sim_index:03d}{p.suffix}"
                    )
                cloned_results = [
                    HaplotypeResult(
                        hr.sequence,
                        [RepeatUnit(ru.symbol) for ru in hr.chain],
                        list(hr._repeat_lengths) if hr._repeat_lengths is not None else None,
                    )
                    for hr in base_results
                ]
                run_single_simulation_iteration(
                    iteration_args,
                    config,
                    out_dir,
                    out_base,
                    sim_index,
                    fixed_conf,
                    predefined_chains,
                    dual_mutation_mode,
                    mutation_pair,
                    structure_mutation_info,
                    rng=rng,
                    config_fingerprint=config_fingerprint,
                    precomputed_results=cloned_results,
                )
                stats_path = Path(
                    numbered_filename(
                        out_dir,
                        out_base,
                        sim_index,
                        "simulation_stats.json",
                        variant="mut" if dual_mutation_mode else "",
                    )
                )
                stats_data = read_statistics_report(stats_path)
                fs_summary = stats_data.get("muc1_fs_summary", {})
                sweep_entries.append(
                    {
                        "sim_index": sim_index,
                        "target": f"{target.haplotype_index},{target.repeat_index}",
                        "mutation_name": mut_name,
                        "stats_file": stats_path.name,
                        "frameshift_repeat_index": fs_summary.get("frameshift_repeat_index"),
                        "downstream_frameshifted_repeats": fs_summary.get(
                            "downstream_frameshifted_repeats"
                        ),
                        "muc1_fs_vntr_aa": fs_summary.get("muc1_fs_vntr_aa"),
                        "muc1_fs_translated_aa": fs_summary.get("muc1_fs_translated_aa"),
                        "produces_muc1_fs": fs_summary.get("produces_muc1_fs"),
                        "reading_frame_shift": fs_summary.get("reading_frame_shift"),
                        "wt_allele_repeats": fs_summary.get("wt_allele_repeats"),
                        "mut_allele_repeats": fs_summary.get("mut_allele_repeats"),
                    }
                )

        summary_path = Path(out_dir) / f"{out_base}.sweep_summary.json"
        summary_payload = {
            "mutation_name": mut_name,
            "sweep_spec": args.sweep_mutation_positions,
            "exploratory_research_use_only": True,
            "exploratory_note": EXPLORATORY_PROGNOSIS_NOTE,
            "positions": sweep_entries,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=4), encoding="utf-8")
        logging.info(
            "Mutation position sweep completed (%d positions): %s",
            len(sweep_entries),
            summary_path,
        )
        return

    # Run haplotype generation ONLY
    total_iterations = len(simulation_configs)

    # Show progress bar only for series mode (DRY - no code duplication)
    # Use nullcontext for single iterations to avoid if/else duplication
    progress_ctx = (
        click.progressbar(
            simulation_configs,
            label=f"Simulating {total_iterations} iterations",
            show_eta=True,
            show_pos=True,
        )
        if total_iterations > 1
        else nullcontext(simulation_configs)
    )

    with progress_ctx as configs:
        for sim_index, fixed_conf in enumerate(configs, start=1):
            iteration_args = args
            snp_out_file = getattr(args, "random_snp_output_file", None)
            if total_iterations > 1 and snp_out_file:
                p = Path(snp_out_file)
                numbered_snp_file = str(p.parent / f"{p.stem}.{sim_index:03d}{p.suffix}")
                iteration_args = copy.copy(args)
                iteration_args.random_snp_output_file = numbered_snp_file
            run_single_simulation_iteration(
                iteration_args,
                config,
                out_dir,
                out_base,
                sim_index,
                fixed_conf,
                predefined_chains,
                dual_mutation_mode,
                mutation_pair,
                structure_mutation_info,
                rng=rng,
                config_fingerprint=config_fingerprint,
            )

    logging.info("Haplotype generation completed successfully.")
