"""Helper functions for the loopless MILP formulations."""

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
from optlang.symbolics import Zero


if TYPE_CHECKING:
    from optlang.interface import Constraint, Variable

    from cobra import Model, Reaction


# Reaction energies encode direction only. Their scale is independent of flux.
_ENERGY_BOUND = 1000.0


def _add_constraints(
    model: "Model", constraints: List[Tuple["Constraint", Dict["Variable", float]]]
) -> None:
    """Add constraints to the model and set their linear coefficients."""
    model.add_cons_vars([constraint for constraint, _ in constraints])
    model.solver.update()
    for constraint, coefficients in constraints:
        constraint.set_linear_coefficients(coefficients)


def add_nullspace_energies(
    model: "Model",
    reactions: List["Reaction"],
    n_int: np.ndarray,
    zero_cutoff: float,
) -> List[Dict["Variable", float]]:
    """Add an energy variable G_i per reaction with N_int @ G = 0.

    The rows of `n_int` are the basis vectors of the nullspace and its columns
    correspond to `reactions`.

    Returns the energy of each reaction as coefficients of a linear expression.
    """
    prob = model.problem
    energies = [prob.Variable(f"delta_g_{rxn.id}") for rxn in reactions]
    model.add_cons_vars(energies)
    nullspace_constraints = [
        (
            prob.Constraint(Zero, lb=0, ub=0, name=f"nullspace_constraint_{i}"),
            {
                energy: coefficient
                for energy, coefficient in zip(energies, row)
                if abs(coefficient) > zero_cutoff
            },
        )
        for i, row in enumerate(n_int)
    ]
    _add_constraints(model, nullspace_constraints)
    return [{energy: 1.0} for energy in energies]


def add_potential_energies(
    model: "Model", reactions: List["Reaction"], zero_cutoff: float
) -> List[Dict["Variable", float]]:
    """Express reaction energies as G = S_int.T @ potentials.

    Use the stoichiometry of each reaction directly so there is no need to
    construct a dense stoichiometric matrix for the potential formulation.
    """
    potentials = {}
    energies = []
    for reaction in reactions:
        energy = {}
        for metabolite, coefficient in reaction.metabolites.items():
            if abs(coefficient) <= zero_cutoff:
                continue
            if metabolite not in potentials:
                potentials[metabolite] = model.problem.Variable(
                    f"potential_{len(potentials)}"
                )
            energy[potentials[metabolite]] = coefficient
        energies.append(energy)
    model.add_cons_vars(list(potentials.values()))
    return energies


def add_indicators(
    model: "Model",
    reactions: List["Reaction"],
    energies: List[Dict["Variable", float]],
) -> None:
    """Add one indicator per reaction that couples its direction to its energy."""
    prob = model.problem
    to_add = []
    energy_ranges = []
    for rxn, energy in zip(reactions, energies):
        # indicator variable a_i
        indicator = prob.Variable(f"indicator_{rxn.id}", type="binary")
        # lb_i * (1 - a_i) <= v_i <= ub_i * a_i
        on_off_forward = prob.Constraint(
            rxn.flux_expression - rxn.upper_bound * indicator,
            ub=0,
            name=f"on_off_forward_{rxn.id}",
        )
        on_off_reverse = prob.Constraint(
            rxn.flux_expression + rxn.lower_bound * indicator,
            lb=rxn.lower_bound,
            name=f"on_off_reverse_{rxn.id}",
        )
        to_add.extend([indicator, on_off_forward, on_off_reverse])
        # 1 <= G_i + (M + 1) * a_i <= M
        energy_range = prob.Constraint(
            Zero, lb=1, ub=_ENERGY_BOUND, name=f"delta_g_range_{rxn.id}"
        )
        energy_ranges.append((energy_range, {**energy, indicator: _ENERGY_BOUND + 1}))
    model.add_cons_vars(to_add)
    _add_constraints(model, energy_ranges)


def add_directional_indicators(
    model: "Model",
    reactions: List["Reaction"],
    energies: List[Dict["Variable", float]],
    flux_threshold: float,
) -> None:
    """Add one indicator per reaction direction, coupled to the energy.

    An active indicator requires a flux of at least `flux_threshold` in its
    direction. At most one indicator per reaction can be active.
    """
    prob = model.problem
    to_add = []
    energy_ranges = []
    for rxn, energy in zip(reactions, energies):
        # indicator variables a_i+ and a_i-
        indicator_maximum = prob.Variable(f"indicator_maximum_{rxn.id}", type="binary")
        indicator_minimum = prob.Variable(f"indicator_minimum_{rxn.id}", type="binary")
        single_direction = prob.Constraint(
            indicator_maximum + indicator_minimum,
            ub=1,
            name=f"single_nonzero_direction_{rxn.id}",
        )
        # flux_threshold * a_i+ <= v_i+ <= ub_i * a_i+
        on_off_maximum1 = prob.Constraint(
            rxn.forward_variable - rxn.upper_bound * indicator_maximum,
            ub=0,
            name=f"on_off_maximum1_{rxn.id}",
        )
        on_off_maximum2 = prob.Constraint(
            rxn.forward_variable - flux_threshold * indicator_maximum,
            lb=0,
            name=f"on_off_maximum2_{rxn.id}",
        )
        # flux_threshold * a_i- <= v_i- <= -lb_i * a_i-
        on_off_minimum1 = prob.Constraint(
            rxn.reverse_variable + rxn.lower_bound * indicator_minimum,
            ub=0,
            name=f"on_off_minimum1_{rxn.id}",
        )
        on_off_minimum2 = prob.Constraint(
            rxn.reverse_variable - flux_threshold * indicator_minimum,
            lb=0,
            name=f"on_off_minimum2_{rxn.id}",
        )
        to_add.extend(
            [
                indicator_maximum,
                indicator_minimum,
                single_direction,
                on_off_maximum1,
                on_off_maximum2,
                on_off_minimum1,
                on_off_minimum2,
            ]
        )
        # G_i <= -(M + 1) * a_i+ + M
        energy_range_maximum = prob.Constraint(
            Zero, ub=_ENERGY_BOUND, name=f"delta_g_range_maximum_{rxn.id}"
        )
        energy_ranges.append(
            (energy_range_maximum, {**energy, indicator_maximum: _ENERGY_BOUND + 1})
        )
        # G_i >= (M + 1) * a_i- - M
        energy_range_minimum = prob.Constraint(
            Zero, lb=-_ENERGY_BOUND, name=f"delta_g_range_minimum_{rxn.id}"
        )
        energy_ranges.append(
            (energy_range_minimum, {**energy, indicator_minimum: -(_ENERGY_BOUND + 1)})
        )
    model.add_cons_vars(to_add)
    _add_constraints(model, energy_ranges)
