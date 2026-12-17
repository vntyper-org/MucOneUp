"""
Mutation application functions for MucOneUp CLI.

Single Responsibility: Parse mutation targets and apply mutations to haplotypes.
"""

import logging
import random as _random_module

from ..exceptions import MutationError, ValidationError
from ..mutate import apply_mutations, select_interior_conversion_positions
from ..type_defs import HaplotypeResult, MutationTarget, RepeatUnit


def parse_mutation_targets(
    mutation_targets_list: list[str | tuple[int, int]],
) -> list[MutationTarget]:
    """
    Parse mutation target strings into MutationTarget objects.

    Args:
        mutation_targets_list: List of "haplotype,repeat" strings

    Returns:
        List of MutationTarget objects

    Raises:
        ValidationError: If target format is invalid
    """
    mutation_positions = []
    for t in mutation_targets_list:
        try:
            if isinstance(t, str):
                hap_str, rep_str = t.split(",")
                hap_i = int(hap_str)
                rep_i = int(rep_str)
            elif isinstance(t, tuple) and len(t) == 2:
                hap_i, rep_i = t
            else:
                raise ValueError(f"Unexpected target format: {t}")
            mutation_positions.append(MutationTarget(hap_i, rep_i))
        except Exception as e:
            raise ValidationError(f"Invalid --mutation-targets format: '{t}' ({e})") from e
    return mutation_positions


def find_random_mutation_target(
    results: list[HaplotypeResult],
    config: dict,
    mutation_name: str,
    rng: _random_module.Random | None = None,
) -> list[MutationTarget]:
    """
    Find random valid targets for mutation.

    Falls back deterministically to interior non-conserved positions (2 .. N-1,
    skipping conserved 1..5 / 6..9 anchors) when no repeat matches
    ``allowed_repeats``, provided ``strict_mode`` is False and at least one
    allowed target motif exists in ``config["repeats"]``.

    Args:
        results: List of HaplotypeResult objects
        config: Configuration dictionary
        mutation_name: Name of mutation to apply

    Returns:
        List with single MutationTarget

    Raises:
        MutationError: If mutation not found, strict_mode forbids conversion,
            or no valid targets exist
    """
    if "mutations" not in config or mutation_name not in config["mutations"]:
        raise MutationError(
            f"Mutation '{mutation_name}' not in config['mutations']. "
            f"Available mutations: {list(config.get('mutations', {}).keys())}"
        )

    mut_def = config["mutations"][mutation_name]
    allowed_repeats = set(mut_def["allowed_repeats"])
    possible_targets = []

    for hap_idx, hr in enumerate(results, start=1):
        for rep_idx, unit in enumerate(hr.chain, start=1):
            if unit.symbol in allowed_repeats:
                possible_targets.append(MutationTarget(hap_idx, rep_idx))

    if not possible_targets:
        strict_mode = bool(mut_def.get("strict_mode", False))
        if strict_mode:
            raise MutationError(
                f"No repeats match 'allowed_repeats' for '{mutation_name}' "
                f"and strict_mode=True forbids motif conversion. "
                f"Allowed repeats: {mut_def['allowed_repeats']}"
            )
        repeats_dict = config.get("repeats") or {}
        if allowed_repeats & set(repeats_dict.keys()):
            possible_targets = [
                MutationTarget(hap_idx, rep_idx)
                for hap_idx, hr in enumerate(results, start=1)
                for rep_idx in select_interior_conversion_positions(hr.chain)
            ]
            if possible_targets:
                logging.warning(
                    "No repeats match allowed_repeats %s for '%s'; selecting from %d "
                    "interior non-conserved positions for permissive motif conversion.",
                    mut_def["allowed_repeats"],
                    mutation_name,
                    len(possible_targets),
                )

    if not possible_targets:
        raise MutationError(
            f"No repeats match 'allowed_repeats' for '{mutation_name}'. "
            f"Allowed repeats: {mut_def['allowed_repeats']}"
        )

    _rng = rng if rng is not None else _random_module
    return [_rng.choice(possible_targets)]


def resolve_sweep_mutation_positions(
    spec: str,
    results: list[HaplotypeResult],
    config: dict,
    mutation_name: str,
) -> list[MutationTarget]:
    """Resolve ``--sweep-mutation-positions`` into ordered ``MutationTarget`` entries.

    Supported formats (optional ``<hap>:`` prefix defaults to haplotype 1):
      - ``auto``: spans early/mid/late VNTR tertiles and the exploratory 780 aa
        boundary (39 repeats upstream of Repeat 9, Ouahmane et al. 2026) across
        valid ``allowed_repeats`` positions.
      - ``auto:<N>``: selects ``N`` evenly spaced valid positions, snapping the
        closest interior point to the 780 aa boundary when ``N >= 3``.
      - ``p1,p2,...``: explicit 1-based repeat indices on the target haplotype.
    """
    raw = spec.strip()
    if not raw:
        raise ValidationError("--sweep-mutation-positions cannot be empty")

    if "mutations" not in config or mutation_name not in config["mutations"]:
        raise MutationError(
            f"Mutation '{mutation_name}' not in config['mutations']. "
            f"Available mutations: {list(config.get('mutations', {}).keys())}"
        )

    hap_idx = 1
    body = raw
    if ":" in raw and not raw.lower().startswith("auto:"):
        hap_part, body = raw.split(":", 1)
        try:
            hap_idx = int(hap_part.strip())
        except ValueError as e:
            raise ValidationError(
                f"Invalid haplotype prefix in --sweep-mutation-positions: '{spec}'"
            ) from e
        body = body.strip()

    if not (1 <= hap_idx <= len(results)):
        raise ValidationError(f"Sweep haplotype index {hap_idx} out of range (1..{len(results)})")

    chain = results[hap_idx - 1].chain
    total_units = len(chain)
    mut_def = config["mutations"][mutation_name]
    allowed_repeats = set(mut_def["allowed_repeats"])
    valid_pos = [idx for idx, unit in enumerate(chain, start=1) if unit.symbol in allowed_repeats]

    body_lower = body.lower()
    if body_lower == "auto" or body_lower.startswith("auto:"):
        if not valid_pos:
            strict_mode = bool(mut_def.get("strict_mode", False))
            if strict_mode:
                raise MutationError(
                    f"No repeats on haplotype {hap_idx} match 'allowed_repeats' for "
                    f"'{mutation_name}' and strict_mode=True forbids motif conversion: "
                    f"{mut_def['allowed_repeats']}"
                )
            repeats_dict = config.get("repeats") or {}
            if allowed_repeats & set(repeats_dict.keys()):
                valid_pos = select_interior_conversion_positions(chain)
                if valid_pos:
                    logging.warning(
                        "No repeats on haplotype %d match allowed_repeats %s for '%s'; "
                        "using %d interior non-conserved positions for permissive motif conversion.",
                        hap_idx,
                        mut_def["allowed_repeats"],
                        mutation_name,
                        len(valid_pos),
                    )
        if not valid_pos:
            raise MutationError(
                f"No repeats on haplotype {hap_idx} match 'allowed_repeats' for "
                f"'{mutation_name}': {mut_def['allowed_repeats']}"
            )
        # Exploratory 780 aa boundary (39 * 20 aa downstream repeats, Ouahmane et al. 2026)
        boundary_pos = max(1, total_units - 39)
        closest_boundary = min(valid_pos, key=lambda p: abs(p - boundary_pos))

        if body_lower == "auto":
            n_valid = len(valid_pos)
            quantile_indices = [
                0,
                round(0.25 * (n_valid - 1)),
                round(0.50 * (n_valid - 1)),
                round(0.75 * (n_valid - 1)),
                n_valid - 1,
            ]
            chosen_set = {valid_pos[i] for i in quantile_indices}
            if total_units > 39 and valid_pos[0] <= boundary_pos <= valid_pos[-1]:
                chosen_set.add(closest_boundary)
            chosen_positions = sorted(chosen_set)
        else:
            count_str = body.split(":", 1)[1].strip()
            try:
                count = int(count_str)
            except ValueError as e:
                raise ValidationError(
                    f"Invalid auto count in --sweep-mutation-positions: '{spec}'"
                ) from e
            if count < 1:
                raise ValidationError(
                    f"Auto sweep count must be >= 1 in --sweep-mutation-positions (got {count})"
                )
            if count >= len(valid_pos):
                chosen_positions = list(valid_pos)
            elif count == 1:
                chosen_positions = [valid_pos[len(valid_pos) // 2]]
            else:
                step = (len(valid_pos) - 1) / (count - 1)
                chosen_positions = [valid_pos[round(i * step)] for i in range(count)]
                if (
                    count >= 3
                    and total_units > 39
                    and valid_pos[0] <= boundary_pos <= valid_pos[-1]
                    and closest_boundary not in chosen_positions
                ):
                    interior = range(1, len(chosen_positions) - 1)
                    nearest_slot = min(
                        interior, key=lambda idx: abs(chosen_positions[idx] - closest_boundary)
                    )
                    chosen_positions[nearest_slot] = closest_boundary
                chosen_positions = sorted(set(chosen_positions))
        return [MutationTarget(hap_idx, pos) for pos in chosen_positions]

    # Explicit comma-separated 1-based repeat positions
    chosen_positions = []
    seen: set[int] = set()
    for token in body.split(","):
        tok = token.strip()
        if not tok:
            raise ValidationError(f"Empty position in --sweep-mutation-positions: '{spec}'")
        try:
            pos = int(tok)
        except ValueError as e:
            raise ValidationError(
                f"Invalid repeat index '{tok}' in --sweep-mutation-positions: '{spec}'"
            ) from e
        if not (1 <= pos <= total_units):
            raise ValidationError(
                f"Sweep repeat position {pos} out of range (1..{total_units}) on haplotype {hap_idx}"
            )
        if pos in seen:
            raise ValidationError(
                f"Duplicate repeat position {pos} in --sweep-mutation-positions: '{spec}'"
            )
        seen.add(pos)
        chosen_positions.append(pos)

    return [MutationTarget(hap_idx, pos) for pos in chosen_positions]


def apply_mutation_pipeline(
    args,
    config,
    results,
    mutation_name,
    dual_mutation_mode,
    mutation_pair,
    rng: _random_module.Random | None = None,
) -> tuple[
    list[HaplotypeResult], list[HaplotypeResult] | None, dict | None, list[MutationTarget] | None
]:
    """
    Apply mutations based on configuration.

    Single Responsibility: Mutation application logic.

    Args:
        args: Command-line arguments
        config: Configuration dictionary
        results: Haplotype results
        mutation_name: Name of mutation to apply
        dual_mutation_mode: Whether in dual mutation mode
        mutation_pair: Pair of mutation names (for dual mode)

    Returns:
        Tuple of (results, mutated_results, mutated_units, mutation_positions)

    Raises:
        MutationError: If mutation application fails
        ValidationError: If mutation targets are invalid
    """
    mutated_results = None
    mutated_units = None
    mutation_positions = None

    if not mutation_name:
        return results, mutated_results, mutated_units, mutation_positions

    logging.info("Applying mutation: %s", mutation_name)

    if dual_mutation_mode:
        # Dual mode: keep normal, create mutated. Drop 'm' markers carried in from a
        # structure file: the normal haplotypes have no mutation applied (#161).
        normal_results = [
            HaplotypeResult(
                hr.sequence, [RepeatUnit(ru.symbol) for ru in hr.chain], hr._repeat_lengths
            )
            for hr in results
        ]
        results = normal_results

        if args.mutation_targets:
            mutation_positions = parse_mutation_targets(args.mutation_targets)
        else:
            mutation_positions = find_random_mutation_target(
                results, config, mutation_pair[1], rng=rng
            )

        try:
            mutated_results, mutated_units = apply_mutations(
                config=config,
                results=[
                    HaplotypeResult(hr.sequence, list(hr.chain), hr._repeat_lengths)
                    for hr in results
                ],
                mutation_name=mutation_pair[1],
                targets=mutation_positions,
                rng=rng,
            )
            logging.info("Dual mutation applied for mutated version.")
            return normal_results, mutated_results, mutated_units, mutation_positions
        except Exception as e:
            raise MutationError(f"Dual mutation application failed: {e}") from e
    else:
        # Single mode: mutate in place
        if args.mutation_targets:
            mutation_positions = parse_mutation_targets(args.mutation_targets)
        else:
            mutation_positions = find_random_mutation_target(
                results, config, mutation_name, rng=rng
            )

        try:
            results, mutated_units = apply_mutations(
                config=config,
                results=results,
                mutation_name=mutation_name,
                targets=mutation_positions,
                rng=rng,
            )
            logging.info("Mutation applied at targets: %s", mutation_positions)
            return results, mutated_results, mutated_units, mutation_positions
        except Exception as e:
            raise MutationError(f"Mutation application failed: {e}") from e
