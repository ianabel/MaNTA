"""Pitch-angle grids for the yancc solves: fixed, or adapted to each solve.

A uniform grid in pitch angle resolves the trapped-passing boundary layer only
down to a collisionality set by nalpha, and the layer that carries the 1/nu
radial flux narrows as the suprathermal particles that carry it become less
collisional. yancc's DKEGaussianPitchAngleGrid clusters the nodes in that layer,
more tightly at lower collisionality, from the species, field and Er of the
solve -- so it is rebuilt for every solve, at every node (about 1 ms warm, and
no recompilation: only the node positions change, never a shape).

`AdaptivePitchGrid` stands where a yancc pitch grid goes -- yancc_data holds it,
and every function that passes a pitch grid on passes it unchanged -- and
`resolve_pitchgrid` turns it into the real grid at the solve, where the plasma
it depends on is known.

Derivatives follow the nodes as they move: d(flux)/d(nodes) d(nodes)/d(state)
is the sensitivity of the discretisation error to where the nodes sit, small
where the grid resolves the flux, but without it the Jacobian is not that of
the flux the solve sees (d ln Q / d ln T was 1-2% off at 53 nodes). Reverse mode
through yancc's Newton-Cotes weights is NaN (a where-division in
_composite_newton_cotes_weights), and both the transport Jacobian and the
optimiser's field Jacobian are jacrev's, so `_nodes` carries its own rule.

Needs yancc's nonuniform branch until it merges.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


class AdaptivePitchGrid(eqx.Module):
    """A pitch grid to be built per solve by `resolve_pitchgrid`.

    nalpha : number of pitch-angle nodes, as for a uniform grid.
    floor : yancc's minimum relative node density away from the clusters.
    """

    nalpha: int = eqx.field(static=True)
    floor: float = eqx.field(static=True, default=0.2)


def _constant(tree):
    """`tree` with no derivative flowing through its float arrays."""
    dynamic, static = eqx.partition(tree, eqx.is_inexact_array)
    return eqx.combine(jax.lax.stop_gradient(dynamic), static)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _nodes(nalpha, density, params):
    """(alpha, xi, wxi) of yancc's grid of `nalpha` nodes with this density."""
    from yancc.velocity_grids import NonUniformPitchAngleGrid

    grid = NonUniformPitchAngleGrid(nalpha, density, params)
    return grid.alpha, grid.xi, grid.wxi


@_nodes.defjvp
def _nodes_jvp(nalpha, density, primals, tangents):
    # The density has a handful of parameters, so form d(nodes)/d(params)
    # outright, in forward mode, where yancc's weights differentiate cleanly.
    # Reverse mode then transposes this product and never sees the weights.
    flat, unravel = ravel_pytree(primals[0])
    dflat, _ = ravel_pytree(tangents[0])

    def nodes(p):
        out = _nodes.fun(nalpha, density, unravel(p))
        return out, out

    jac, out = jax.jacfwd(nodes, has_aux=True)(flat)
    return out, jax.tree.map(lambda J: J @ dflat, jac)


def _differentiable(grid):
    """`grid`, a yancc clustered grid, with nodes and weights that can be
    differentiated in either mode with respect to what it was built from."""
    density_map = grid.density_map
    nodes = _nodes(grid.nalpha, density_map.density, density_map.params)
    # the map is only used again to coarsen the grid for the preconditioner,
    # which the solution does not depend on
    return eqx.tree_at(
        lambda g: (g.alpha, g.xi, g.wxi, g.density_map),
        grid,
        (*nodes, _constant(density_map)),
    )


def resolve_pitchgrid(pitchgrid, field, species, Erho):
    """The pitch grid for one solve: `pitchgrid` itself if it is a yancc grid,
    or, for an AdaptivePitchGrid, yancc's DKEGaussianPitchAngleGrid for these
    species, field and Er."""
    if not isinstance(pitchgrid, AdaptivePitchGrid):
        return pitchgrid
    try:
        from yancc.velocity_grids import DKEGaussianPitchAngleGrid
    except ImportError as e:
        raise ImportError(
            "pitch_grid='adaptive' needs DKEGaussianPitchAngleGrid, from yancc's "
            "nonuniform branch"
        ) from e
    # Er arrives as the one-entry aux vector; the grid wants a scalar
    Erho = jnp.reshape(jnp.asarray(Erho), ())
    return _differentiable(
        DKEGaussianPitchAngleGrid(
            pitchgrid.nalpha, field, species, Erho, floor=pitchgrid.floor
        )
    )


def resolve_mdke_pitchgrid(pitchgrid, field, nuhat, erhohat):
    """`resolve_pitchgrid` for one monoenergetic solve: an AdaptivePitchGrid
    becomes yancc's MDKEGaussianPitchAngleGrid, clustered for this speed's own
    nuhat and erhohat."""
    if not isinstance(pitchgrid, AdaptivePitchGrid):
        return pitchgrid
    try:
        from yancc.velocity_grids import MDKEGaussianPitchAngleGrid
    except ImportError as e:
        raise ImportError(
            "pitch_grid='adaptive' needs MDKEGaussianPitchAngleGrid, from yancc's "
            "nonuniform branch"
        ) from e
    return _differentiable(
        MDKEGaussianPitchAngleGrid(
            pitchgrid.nalpha, field, erhohat, nuhat, floor=pitchgrid.floor
        )
    )
