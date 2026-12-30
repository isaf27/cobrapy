"""Provide a function to find blocked reactions in a model."""

import logging
from math import isfinite
from typing import TYPE_CHECKING, List, Optional, Union

from ..core import get_solution
from .helpers import normalize_cutoff


if TYPE_CHECKING:
    from pandas import DataFrame

    from cobra import Model, Reaction


logger = logging.getLogger(__name__)
_CUTOFF_FACTOR = 10


class BlockedReactionsResult(List[str]):
    """List of the identifiers of reactions that are blocked in both directions.

    Attributes
    ----------
    forward_blocked : list of str
        Identifiers of reactions that cannot carry positive flux.
    reverse_blocked : list of str
        Identifiers of reactions that cannot carry negative flux.
    """

    def __init__(self, forward_blocked: List[str], reverse_blocked: List[str]) -> None:
        """Initialize the list from the reactions blocked in each direction."""
        reverse_blocked_set = set(reverse_blocked)
        super().__init__(
            rxn_id for rxn_id in forward_blocked if rxn_id in reverse_blocked_set
        )
        self.forward_blocked = forward_blocked
        self.reverse_blocked = reverse_blocked


def _warn_near_zero_cutoff_fluxes(flux_span: "DataFrame", zero_cutoff: float) -> None:
    """Warn if FVA results are close to the blocked reaction cutoff."""
    lower_bound = zero_cutoff / _CUTOFF_FACTOR
    upper_bound = _CUTOFF_FACTOR * zero_cutoff

    closest_below = None
    closest_above = None
    for direction in ("minimum", "maximum"):
        for reaction_id, flux in flux_span[direction].dropna().items():
            dir_flux = flux * (1 if direction == "maximum" else -1)
            if dir_flux < lower_bound or dir_flux > upper_bound:
                continue
            flux_info = (dir_flux, reaction_id, direction, flux)
            if dir_flux < zero_cutoff:
                if closest_below is None or dir_flux > closest_below[0]:
                    closest_below = flux_info
            elif closest_above is None or dir_flux < closest_above[0]:
                closest_above = flux_info

    if closest_below is None and closest_above is None:
        return

    formatted_fluxes = []
    for label, flux_info in (("below", closest_below), ("above", closest_above)):
        if flux_info is None:
            continue
        _, reaction_id, direction, flux = flux_info
        formatted_fluxes.append(
            f"closest {label}: {reaction_id} ({direction}={flux:.3g})"
        )

    fluxes = ", ".join(formatted_fluxes)
    logger.warning(
        "Some reactions have flux bounds close to "
        f"zero_cutoff={zero_cutoff}, which may make "
        f"the blocked reaction result sensitive to numerical tolerance: {fluxes}.",
    )


def find_blocked_reactions(
    model: "Model",
    reaction_list: Optional[List[Union["Reaction", str]]] = None,
    zero_cutoff: Optional[float] = None,
    open_exchanges: bool = False,
    processes: Optional[int] = None,
    loopless: Optional[str] = None,
    abs_flux_clip: Optional[float] = 0.1,
) -> "BlockedReactionsResult":
    """Find reactions that cannot carry flux in one or both directions.

    A direction is blocked if the largest attainable flux in that direction
    is below `zero_cutoff`. The search uses the exchange bounds of the model
    unless `open_exchanges` is set. It does not impose an objective bound.

    Parameters
    ----------
    model : cobra.Model
        The model to analyze.
    reaction_list : list of cobra.Reaction or str, optional
        List of reactions to consider, the default includes all model
        reactions (default None).
    zero_cutoff : float, optional
        Minimum flux magnitude considered active (default `model.tolerance`).
    open_exchanges : bool, optional
        Allow uptake and secretion through all exchanges (default False).
        Sink and demand reactions keep their bounds.
    processes : int, optional
        Number of processes for FVA. Defaults to the global configuration.
    loopless : str, "fastSNP" or "potentials", optional
        Exclude internal cycles using the selected loopless formulation.
        A direction that can carry flux only in a cycle then counts as
        blocked (default None).
    abs_flux_clip : float, optional
        Limit the flux bounds computed internally by FVA to this magnitude
        (default 0.1). Must be at least `zero_cutoff` and greater than
        `model.tolerance`. Pass None to compute the full bounds.

    Returns
    -------
    BlockedReactionsResult
        A list of reaction IDs blocked in both directions, in the order
        requested. The attributes ``forward_blocked`` and ``reverse_blocked``
        list the IDs blocked in each direction.

    Raises
    ------
    cobra.exceptions.Infeasible
        If there is no feasible flux distribution under the chosen constraints.

    Notes
    -----
    To compare several cutoffs, run :func:`flux_variability_analysis` once
    with `fraction_of_optimum=None` and compare the resulting bounds with
    each cutoff. Choose a clip at least as large as the largest cutoff.
    """
    # variability also re-exports this function for existing callers.
    from .variability import flux_variability_analysis

    if loopless not in (None, "potentials", "fastSNP"):
        raise ValueError(
            "The `loopless` argument must be either None, 'potentials', "
            f"or 'fastSNP', not {loopless!r}."
        )

    zero_cutoff = normalize_cutoff(model, zero_cutoff)

    if not isfinite(zero_cutoff):
        raise ValueError("`zero_cutoff` must be finite.")
    if abs_flux_clip is not None and abs_flux_clip < zero_cutoff:
        raise ValueError(
            "The `abs_flux_clip` argument must not be smaller than `zero_cutoff`."
        )

    with model:
        if open_exchanges:
            finite_bounds = (
                abs(b) for r in model.reactions for b in r.bounds if isfinite(b)
            )
            max_bound = max(1000.0, max(finite_bounds, default=0.0))
            for reaction in model.exchanges:
                reaction.bounds = (
                    min(reaction.lower_bound, -max_bound),
                    max(reaction.upper_bound, max_bound),
                )

        if reaction_list is None:
            reaction_list = model.reactions
        else:
            reaction_list = model.reactions.get_by_any(reaction_list)
        reaction_ids = list(dict.fromkeys(reaction.id for reaction in reaction_list))

        if loopless is None:
            model.slim_optimize(error_value=None)
            solution = get_solution(model, reactions=reaction_list)
            # Skip directions already carrying flux beyond the range checked
            # by the cutoff warning. A cyclic flux provides no such evidence
            # for a loopless analysis.
            clear_flux = _CUTOFF_FACTOR * zero_cutoff
            forward_unknown = solution.fluxes[
                solution.fluxes <= clear_flux
            ].index.tolist()
            reverse_unknown = solution.fluxes[
                solution.fluxes >= -clear_flux
            ].index.tolist()
            reaction_list = [
                (reaction_id, "maximum") for reaction_id in forward_unknown
            ] + [(reaction_id, "minimum") for reaction_id in reverse_unknown]

        flux_span = flux_variability_analysis(
            model,
            reaction_list=reaction_list,
            loopless=loopless,
            fraction_of_optimum=None,
            abs_flux_clip=abs_flux_clip,
            processes=processes,
        )
        flux_span = flux_span.loc[reaction_ids]
        _warn_near_zero_cutoff_fluxes(flux_span, zero_cutoff)

        # A direction is blocked if its flux bound is below the cutoff. Bounds
        # that were not computed are NaN and compare as False.
        forward_blocked = flux_span.index[flux_span["maximum"] < zero_cutoff].tolist()
        reverse_blocked = flux_span.index[flux_span["minimum"] > -zero_cutoff].tolist()

        return BlockedReactionsResult(forward_blocked, reverse_blocked)
