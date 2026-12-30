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
    add_nullspace_energies,
    add_potential_energies,
)


if TYPE_CHECKING:
    from cobra import Model, Reaction, Solution


def _warn_if_flux_threshold_too_small(
    model: "Model", flux_threshold: float, max_bound: float
) -> None:
    """Warn when rounding a binary variable to zero can hide appreciable flux."""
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
    """Add constraints that exclude internal cycles from feasible fluxes.

    This modifies the model in place. Use :func:`loopless_solution` to remove
    loops from a single flux distribution without adding integer variables.

    Parameters
    ----------
    model : cobra.Model
        The model to which to add the constraints.
    zero_cutoff : positive float, optional
        Cutoff used for null space. Coefficients with an absolute value
        smaller than `zero_cutoff` are considered to be zero. The default
        uses the `model.tolerance` (default None).
    method : str, "original", "fastSNP", or "potentials", optional
        The "original" formulation uses a nullspace basis [1]_. The
        default "fastSNP" computes a sparse basis with Fast-SNP [2]_.
        The "potentials" formulation expresses reaction energies as linear
        combinations of metabolite potentials [3]_.
    reactions : list of str, optional
        Restrict loop removal to cycles within these reactions. Each listed
        internal reaction gets indicators. By default, the method selects
        internal reactions that can participate in cycles.
    flux_threshold : positive float, optional
        Set a minimum absolute flux for active reactions. Each constrained
        reaction then has one binary indicator per direction. The minimum
        flux in each direction is `flux_threshold` times its indicator.
        By default, one indicator controls the sign of the flux and there
        is no minimum magnitude.

    Notes
    -----
    With directional indicators (`flux_threshold` set), the solver can treat
    a small positive indicator as zero. The corresponding flux can still be
    as large as the absolute flux bound times the integrality tolerance.
    Keep this product well below `flux_threshold`. If necessary, increase
    `flux_threshold`, tighten the integrality tolerance or reduce the maximum
    bound with :func:`cobra.manipulation.clip_reaction_bounds`.

    The auxiliary reaction energies encode the signs of the fluxes. Their
    absolute values are bounded by 1000, independently of the flux bounds.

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
        energies = add_potential_energies(model, constrained_reactions, zero_cutoff)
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
) -> Union[float, Dict[str, float]]:
    """Plugin to get a loopless FVA solution from single FVA iteration.

    Assumes the following about `model` and `reaction`:
    1. The model objective is set to be `reaction`.
    2. The model has been optimized and contains the minimum/maximum flux
       for `reaction`.
    3. The model contains an auxiliary variable called "fva_old_objective"
       denoting the previous objective.

    Parameters
    ----------
    model : cobra.Model
        The model to be used.
    reaction : cobra.Reaction
        The reaction currently minimized/maximized.
    solution : bool, optional
        Whether to return the entire solution or only the minimum/maximum
        for `reaction` (default False).
    zero_cutoff : positive float, optional
        Cutoff used for loop removal. Fluxes with an absolute value smaller
        than `zero_cutoff` are considered to be zero. The default is to use
        `model.tolerance` (default None).

    Returns
    -------
    single float or dict of {str: float}
        Returns the minimized/maximized flux through `reaction` if
        `solution` is False. Otherwise, returns a loopless flux
        solution object containing the minimum/maximum flux for `reaction`.

    """
    zero_cutoff = normalize_cutoff(model, zero_cutoff)

    current = model.objective.value
    sol = get_solution(model)
    objective_dir = model.objective.direction

    # Handle a suddenly infeasible solution,
    # usually due to numerical instability
    if current is None:
        return None

    # boundary reactions can not be part of cycles, but the rest of a solution can
    if reaction.boundary and not solution:
        return current

    with model:
        _add_cycle_free(model, sol.fluxes)
        model.slim_optimize()

        # If the previous optimum is maintained in the loopless solution it was
        # loopless and we are done
        if abs(reaction.flux - current) < zero_cutoff:
            if solution:
                return get_solution(model)
            return current

        # If previous optimum was not in the loopless solution create a new
        # almost loopless solution containing only loops including the current
        # reaction. Than remove all of those loops.
        ll_sol = get_solution(model).fluxes
        reaction.bounds = (current, current)
        model.slim_optimize()
        almost_ll_sol = get_solution(model).fluxes

    with model:
        # find the reactions with loops using the current reaction and remove
        # the loops
        for rxn in model.reactions:
            rid = rxn.id
            if (abs(ll_sol[rid]) < zero_cutoff) and (
                abs(almost_ll_sol[rid]) > zero_cutoff
            ):
                rxn.bounds = max(0, rxn.lower_bound), min(0, rxn.upper_bound)

        if solution:
            best = model.optimize()
        else:
            model.slim_optimize()
            best = reaction.flux
    model.objective.direction = objective_dir
    return best
