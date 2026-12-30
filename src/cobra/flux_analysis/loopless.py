"""Provide functions to remove thermodynamically infeasible loops."""

from typing import TYPE_CHECKING, Dict, List, Optional, Union
from warnings import warn

import numpy as np
from optlang.symbolics import Zero

from ..core import get_solution
from ..util import create_stoichiometric_matrix, nullspace
from .fast_snp import nullspace_fast_snp
from .find_cyclic_reactions import find_cyclic_reactions
from .helpers import normalize_cutoff
from .loopless_constraints import (
    add_directional_indicators,
    add_indicators,
    add_metabolite_potentials,
    add_nullspace_energies,
)


if TYPE_CHECKING:
    from cobra import Model, Reaction, Solution


def _warn_if_flux_threshold_too_small(
    model: "Model", flux_threshold: float, max_bound: float
) -> None:
    """Warn if the solver can treat an active direction as inactive."""
    tolerance = getattr(model.solver.configuration.tolerances, "integrality", None)
    if tolerance is None:
        reason = "The solver does not report its integrality tolerance."
    elif max_bound * tolerance >= 0.5 * flux_threshold:
        reason = (
            "The solver may treat a reaction as inactive even when it carries "
            f"a flux of up to {max_bound * tolerance:g}."
        )
    else:
        return
    warn(
        f"{reason} Please check that the maximum absolute reaction bound "
        f"({max_bound:g}) times the solver's integrality tolerance is well "
        f"below flux_threshold ({flux_threshold:g}). See add_loopless for details.",
        UserWarning,
        stacklevel=3,
    )


def add_loopless(
    model: "Model",
    zero_cutoff: Optional[float] = None,
    method: str = "fastSNP",
    reactions: Optional[List[str]] = None,
    flux_threshold: Optional[float] = None,
) -> None:
    """Add constraints to exclude internal cycles.

    This function changes the model in place. To remove cycles from a single
    flux distribution, use :func:`loopless_solution` instead.

    Parameters
    ----------
    model : cobra.Model
        The model to constrain.
    zero_cutoff : positive float, optional
        Treat coefficients with an absolute value at or below this cutoff
        as zero. Defaults to `model.tolerance`.
    method : str, "original", "fastSNP", or "potentials", optional
        The "original" method uses a nullspace basis [1]_. The default
        method, "fastSNP", computes a sparse basis [2]_. The "potentials"
        method computes reaction energies from metabolite potentials [3]_.
    reactions : list of str, optional
        Limit the constraints to the internal reactions in this list of
        reaction IDs. By default, the method selects internal reactions
        that can participate in cycles.
    flux_threshold : positive float, optional
        Set the minimum absolute flux for each active reaction in the
        selection. For example, with a threshold of 5, a reaction can carry
        zero flux or a flux of at least 5 in either allowed direction.

        With a threshold, each reaction has one binary indicator per
        direction. An indicator of 1 requires at least `flux_threshold` in
        that direction. An indicator of 0 requires zero flux in that
        direction. By default, one indicator sets the direction and
        there is no minimum absolute flux.

    Notes
    -----
    The solver can treat a small positive indicator as zero. The reaction
    can then carry flux up to the absolute reaction bound times the
    integrality tolerance. Keep this product well below `flux_threshold`.
    You can increase `flux_threshold`, tighten the integrality tolerance
    or reduce the bounds with :func:`cobra.manipulation.clip_reaction_bounds`.

    The auxiliary reaction energies specify the flux directions. Their
    absolute values cannot exceed 1000, regardless of the flux bounds.

    References
    ----------
    .. [1] Elimination of thermodynamically infeasible loops in steady-state
       metabolic models. Schellenberger J, Lewis NE, Palsson BO. Biophys J.
       2011 Feb 2;100(3):544-53. doi: 10.1016/j.bpj.2010.12.3707. Erratum
       in: Biophys J. 2011 Mar 2;100(5):1381.
    .. [2] Fast-SNP: a fast matrix pre-processing algorithm for efficient
       loopless flux optimization of metabolic models. Saa PA, Nielsen LK.
       Bioinformatics. 2016 Dec;32(24):3807–3814. doi: 10.1093/bioinformatics/btw555.
    .. [3] Thermodynamic constraints for biochemical networks.
       Beard DA, Babson E, Curtis E, Qian H. J Theor Biol.
       2004 Jun 7;228(3):327-33. doi: 10.1016/j.jtbi.2004.01.008.
    """
    if method not in ["original", "fastSNP", "potentials"]:
        raise ValueError(f"unsupported method: {method}")

    zero_cutoff = normalize_cutoff(model, zero_cutoff)

    if flux_threshold is not None and (
        not np.isfinite(flux_threshold) or flux_threshold <= 0
    ):
        raise ValueError("`flux_threshold` must be positive and finite.")

    if reactions is None and method != "original":
        reactions = find_cyclic_reactions(model, zero_cutoff=zero_cutoff)[0]
    selected = None if reactions is None else set(reactions)
    constrained_reactions = [
        r
        for r in model.reactions
        if not r.boundary and (selected is None or r.id in selected)
    ]
    if not constrained_reactions:
        return

    max_bound = max(abs(b) for r in constrained_reactions for b in r.bounds)
    if not np.isfinite(max_bound):
        raise ValueError(
            "Loopless constraints require finite reaction bounds. Infinite "
            "bounds can be replaced with `cobra.manipulation.clip_reaction_bounds`."
        )
    if flux_threshold is not None:
        _warn_if_flux_threshold_too_small(model, flux_threshold, max_bound)

    if method == "potentials":
        energies = add_metabolite_potentials(model, constrained_reactions, zero_cutoff)
    else:
        indices = [model.reactions.index(r) for r in constrained_reactions]
        s_int = create_stoichiometric_matrix(model)[:, indices]
        s_int = s_int[(np.abs(s_int) > zero_cutoff).any(axis=1)]
        if method == "original":
            n_int = nullspace(s_int).T
            if reactions is None:
                # Reactions outside of the nullspace cannot be part of a loop.
                in_nullspace = (np.abs(n_int) > zero_cutoff).any(axis=0)
                n_int = n_int[:, in_nullspace]
                constrained_reactions = [
                    rxn
                    for rxn, keep in zip(constrained_reactions, in_nullspace)
                    if keep
                ]
        else:
            directions_int = np.sign([rxn.bounds for rxn in constrained_reactions])
            n_int = nullspace_fast_snp(
                model.problem, s_int, directions_int, zero_cutoff=zero_cutoff
            ).T
        energies = add_nullspace_energies(
            model, constrained_reactions, n_int, zero_cutoff
        )

    if flux_threshold is None:
        add_indicators(model, constrained_reactions, energies)
    else:
        add_directional_indicators(
            model, constrained_reactions, energies, flux_threshold
        )


def _add_cycle_free(model: "Model", fluxes: Dict[str, float]) -> None:
    """Add constraints for CycleFreeFlux.

    Parameters
    ----------
    model : cobra.Model
        The model to operate on.
    fluxes : dict of {str: float}
        A dictionary having keys as reaction IDs and values as their flux
        values.

    """
    model.objective = model.solver.interface.Objective(
        Zero, direction="min", sloppy=True
    )
    objective_vars = []
    for rxn in model.reactions:
        # The solver may violate the bounds within its tolerance.
        flux = min(max(fluxes[rxn.id], rxn.lower_bound), rxn.upper_bound)
        if rxn.boundary:
            rxn.bounds = (flux, flux)
            continue
        if flux >= 0:
            rxn.bounds = max(0, rxn.lower_bound), min(flux, rxn.upper_bound)
            objective_vars.append(rxn.forward_variable)
        else:
            rxn.bounds = max(flux, rxn.lower_bound), min(0, rxn.upper_bound)
            objective_vars.append(rxn.reverse_variable)

    model.objective.set_linear_coefficients({v: 1.0 for v in objective_vars})


def loopless_solution(
    model: "Model", fluxes: Optional[Dict[str, float]] = None
) -> "Solution":
    """Convert an existing solution to a loopless one.

    Removes as many loops as possible (see Notes).

    Uses the method from CycleFreeFlux [1]_ and is much faster than
    `add_loopless` and should therefore be the preferred option to get
    loopless flux distributions.

    Parameters
    ----------
    model : cobra.Model
        The model to which to add the constraints.
    fluxes : dict of {str, float}, optional
        A dictionary having keys as reaction IDs and values as their flux
        values. If not None will use the provided flux values to obtain a
        close loopless solution (default None).

    Returns
    -------
    cobra.Solution
        A solution object containing the fluxes with the least amount of
        loops possible or None if the optimization failed (usually happening
        if the flux distribution in `fluxes` is infeasible).

    Notes
    -----
    The returned flux solution has the following properties:

    - It contains the minimal number of loops possible and no loops at all
      if all flux bounds include zero and the objective is not in a cycle.
    - It has the same objective value as the original flux solution and assumes
      that the objective does not participate in a cycle
      (which is usually true since it consumes metabolites).
    - It has the same exact exchange fluxes as the previous solution.
    - All fluxes have the same sign (flow in the same direction) as the
      previous solution.

    When providing fluxes to the method, please note that those have to come from the
    exact same model that you provided, meaning that no bounds or coefficients have
    been changed, and the optimum has remained the same.

    References
    ----------
    .. [1] CycleFreeFlux: efficient removal of thermodynamically infeasible
       loops from flux distributions. Desouki AA, Jarre F, Gelius-Dietrich
       G, Lercher MJ. Bioinformatics. 2015 Jul 1;31(13):2159-65. doi:
       10.1093/bioinformatics/btv096.

    """
    # Need to reoptimize otherwise spurious solution artifacts can cause
    # all kinds of havoc
    # TODO: check solution status
    if fluxes is None:
        sol = model.optimize(objective_sense=None)
        fluxes = sol.fluxes
        opt = sol.objective_value
    else:
        opt = model.slim_optimize()

    with model:
        prob = model.problem
        # Fix the objective
        loopless_obj_constraint = prob.Constraint(
            model.objective.expression,
            lb=opt,
            name="loopless_obj_constraint",
        )
        model.add_cons_vars([loopless_obj_constraint])
        _add_cycle_free(model, fluxes)
        solution = model.optimize(objective_sense=None)
        solution.objective_value = loopless_obj_constraint.primal

    return solution


def loopless_fva_iter(
    model: "Model",
    reaction: "Reaction",
    solution: bool = False,
    zero_cutoff: Optional[float] = None,
) -> Union[float, "Solution"]:
    """Use CycleFreeFlux to remove cycles from one FVA solution.

    Set `reaction` as the model objective and minimize or maximize its flux
    before you call this function.

    Parameters
    ----------
    model : cobra.Model
        The model with the optimal solution.
    reaction : cobra.Reaction
        The reaction you optimized.
    solution : bool, optional
        Set to True to return the full solution (default False).
    zero_cutoff : positive float, optional
        Treat fluxes with an absolute value below this cutoff as zero
        when removing cycles. Defaults to `model.tolerance`.

    Returns
    -------
    float or cobra.Solution
        The flux through `reaction` after cycle removal, or the full
        solution if `solution` is True.
    """
    zero_cutoff = normalize_cutoff(model, zero_cutoff)

    current = model.objective.value
    sol = get_solution(model)
    objective_dir = model.objective.direction

    # A boundary reaction cannot form a cycle. Other reactions in the
    # same solution can still form cycles.
    if reaction.boundary and not solution:
        return current

    with model:
        _add_cycle_free(model, sol.fluxes)
        model.slim_optimize(error_value=None)

        # Cycle removal preserved the optimum if the flux did not change.
        if abs(reaction.flux - current) < zero_cutoff:
            if solution:
                return get_solution(model)
            return current

        # Restore the original flux to identify the cycles it requires.
        ll_sol = get_solution(model).fluxes
        reaction.bounds = (current, current)
        model.slim_optimize(error_value=None)
        almost_ll_sol = get_solution(model).fluxes

    with model:
        # Block reactions that became active when we restored the flux.
        for rxn in model.reactions:
            rid = rxn.id
            if (abs(ll_sol[rid]) < zero_cutoff) and (
                abs(almost_ll_sol[rid]) > zero_cutoff
            ):
                rxn.bounds = max(0, rxn.lower_bound), min(0, rxn.upper_bound)

        if solution:
            best = model.optimize(raise_error=True)
        else:
            model.slim_optimize(error_value=None)
            best = reaction.flux
    model.objective.direction = objective_dir
    return best
