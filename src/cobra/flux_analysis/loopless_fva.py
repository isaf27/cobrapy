"""Helper functions and classes for loopless flux variability analysis."""

from functools import partial
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import optlang
from optlang.symbolics import Zero

from ..core import get_solution
from ..exceptions import Infeasible
from ..util import get_context
from ..util import solver as sutil
from .loopless import add_loopless


if TYPE_CHECKING:
    from pandas import Series

    from cobra import Model


def _constraint_matches_stoichiometry(
    model: "Model",
    constraint: "optlang.interface.Constraint",
    coefficients: Dict["optlang.interface.Variable", float],
) -> bool:
    """Check that the coefficients match the mass balance for this metabolite.

    A user can change the coefficients without changing the constraint name.
    """
    if constraint.name not in model.metabolites:
        return False
    metabolite = model.metabolites.get_by_id(constraint.name)
    expected = {}
    for reaction in metabolite.reactions:
        coefficient = reaction.get_coefficient(metabolite)
        expected[reaction.forward_variable] = coefficient
        expected[reaction.reverse_variable] = -coefficient
    return coefficients == expected


def requires_loopless_for_all_directions(
    model: "Model",
    cyclic_reactions: List[str],
    cyclic_directions: List[Tuple[bool, bool]],
) -> bool:
    """Decide whether FVA must use loopless constraints for every direction.

    Removing a cycle reduces the flux in each direction of the cycle.
    This preserves mass balance and leaves fluxes outside the cycle
    unchanged. However, a lower bound or another constraint can prevent
    this reduction.

    Parameters
    ----------
    model : cobra.Model
        Model with the objective and total flux bounds used for FVA.
    cyclic_reactions : list of str
        Reaction IDs returned by `find_cyclic_reactions`.
    cyclic_directions : list of tuple of bool
        For each reaction, whether its reverse and forward directions can
        participate in a cycle, in that order.

    Returns
    -------
    bool
        True if removing a cycle could violate a constraint. Otherwise,
        FVA only needs loopless constraints for directions that can form
        cycles.
    """
    cyclic_variables = set()
    for reaction_id, directions in zip(cyclic_reactions, cyclic_directions):
        reaction = model.reactions.get_by_id(reaction_id)
        for variable, cyclic in zip(
            (reaction.reverse_variable, reaction.forward_variable), directions
        ):
            if not cyclic:
                continue
            # Decreasing the variable can violate its own lower bound or type.
            if variable.type != "continuous" or (
                variable.lb is not None and variable.lb > 0
            ):
                return True
            cyclic_variables.add(variable)

    if not cyclic_variables:
        return False

    for constraint in model.constraints:
        if constraint.indicator_variable is not None or not constraint.is_Linear:
            return True
        coefficients = constraint.get_linear_coefficients(constraint.variables)
        cyclic_terms = cyclic_variables.intersection(coefficients)
        if not cyclic_terms or _constraint_matches_stoichiometry(
            model, constraint, coefficients
        ):
            continue
        for variable in cyclic_terms:
            coefficient = coefficients[variable]
            if (constraint.lb is not None and coefficient > 0) or (
                constraint.ub is not None and coefficient < 0
            ):
                return True

    return False


def copy_with_loopless_constraints(
    model: "Model", method: str, cyclic_reactions: List[str]
) -> "Model":
    """Copy the model and constrain cycles among the given reactions."""
    loopless_model = model.copy()
    add_loopless(loopless_model, method=method, reactions=cyclic_reactions)
    return loopless_model


def get_verified_loopless_bound(
    model: "Model", reaction_id: str, all_fluxes: bool
) -> Tuple[float, Optional["Series"]]:
    """Recheck a flux bound if its sign disagrees with the binary indicator.

    The solver can accept an indicator close to zero or one. This can
    allow flux in the wrong direction. Fix the indicator to the forward
    direction for a maximum or the reverse direction for a minimum.
    Try the other direction only if the first one is infeasible.
    """
    value = model.objective.value
    indicator = model.variables[f"indicator_{reaction_id}"]
    if abs(value) < model.tolerance or (value > 0) == (indicator.primal > 0.5):
        return value, get_solution(model).fluxes if all_fluxes else None

    bounds = indicator.lb, indicator.ub
    preferred = int(model.objective_direction == "max")
    try:
        indicator.set_bounds(preferred, preferred)
        try:
            value = model.slim_optimize(error_value=None)
        except Infeasible:
            indicator.set_bounds(1 - preferred, 1 - preferred)
            value = model.slim_optimize(error_value=None)
        return value, get_solution(model).fluxes if all_fluxes else None
    finally:
        indicator.set_bounds(*bounds)


def _set_mip_gap(model: "Model", mip_gap: float) -> None:
    """Set the MIP gap until the model context exits.

    This only affects CPLEX and Gurobi.
    """
    solver = sutil.interface_to_str(model.problem)
    problem = model.solver.problem
    if solver == "cplex":
        parameter = problem.parameters.mip.tolerances.mipgap
        reset = partial(parameter.set, parameter.get())
        parameter.set(mip_gap)
    elif solver == "gurobi":
        reset = partial(problem.setParam, "MIPGap", problem.Params.MIPGap)
        problem.Params.MIPGap = mip_gap
    else:
        return
    context = get_context(model)
    if context:
        context(reset)


class ClippedFluxScreening:
    """Find several directions that reach the flux threshold in one solution.

    Each target is a reaction ID paired with "minimum" or "maximum".
    The objective counts targets that reach `flux_threshold` without a
    cycle. Each solve must find at least one new target. Use a model
    context to remove the temporary constraints and restore the objective.
    """

    def __init__(
        self,
        model: "Model",
        method: str,
        cyclic_reactions: List[str],
        targets: List[Tuple[str, str]],
        flux_threshold: float,
    ) -> None:
        """Add the constraints and the objective to the model."""
        # Any solution that contains a new target is sufficient.
        _set_mip_gap(model, 1.0)
        add_loopless(
            model,
            method=method,
            reactions=cyclic_reactions,
            flux_threshold=flux_threshold,
        )
        self._model = model
        self._cyclic_reactions = cyclic_reactions
        self._remaining = {
            (reaction_id, direction): model.variables[
                f"indicator_{direction}_{reaction_id}"
            ]
            for reaction_id, direction in targets
        }
        self._inactive: List[Tuple[str, str]] = []

        coefficients = {indicator: 1 for indicator in self._remaining.values()}
        model.objective = Zero
        model.objective.set_linear_coefficients(coefficients)
        model.objective.direction = "max"

        name = "loopless_fva_any_remaining_target"
        model.add_cons_vars([model.problem.Constraint(Zero, lb=1, name=name)])
        self._any_remaining = model.constraints[name]
        self._any_remaining.set_linear_coefficients(coefficients)

    def next_candidates(self) -> List[Tuple[str, str]]:
        """Return new targets that reach the threshold in this solution.

        Return an empty list when no remaining target can reach the
        threshold under the screening constraints.
        """
        if not self._remaining:
            return []
        self._model.slim_optimize()
        if self._model.solver.status == optlang.interface.INFEASIBLE:
            return []
        sutil.assert_optimal(self._model, "Loopless screening failed")

        variables = self._model.variables
        self._inactive = [
            (reaction_id, direction)
            for reaction_id in self._cyclic_reactions
            for direction in ("maximum", "minimum")
            if variables[f"indicator_{direction}_{reaction_id}"].primal < 0.5
        ]
        candidates = [
            target
            for target, indicator in self._remaining.items()
            if indicator.primal >= 0.5
        ]
        found = {self._remaining.pop(target): 0 for target in candidates}
        self._model.objective.set_linear_coefficients(found)
        self._any_remaining.set_linear_coefficients(found)
        return candidates

    def close_inactive_directions(self, model: "Model") -> None:
        """Block the directions that were inactive in the last solution.

        The remaining directions cannot form a cycle.
        """
        for reaction_id, direction in self._inactive:
            reaction = model.reactions.get_by_id(reaction_id)
            if direction == "maximum":
                reaction.upper_bound = min(reaction.upper_bound, 0.0)
            else:
                reaction.lower_bound = max(reaction.lower_bound, 0.0)
