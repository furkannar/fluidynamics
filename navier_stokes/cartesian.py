r"""Navier-Stokes equations in Cartesian coordinates $(x, y, z)$ with explicit tensors."""
import numpy as np
import sympy as sp

from .base import NavierStokesBase, X, t

# Levi-Civita symbol $\varepsilon_{ijk}$
EPSILON = sp.Array([[[sp.LeviCivita(i, j, k) for k in range(3)] for j in range(3)] for i in range(3)])


class NavierStokes3D(NavierStokesBase):
    r"""Navier-Stokes equations in Cartesian coordinates $(x, y, z)$.

    Fields may be given as sympy expressions in $x, y, z, t$; otherwise generic functions
    $u(x,y,z,t)$, $p(x,y,z,t)$, $T(x,y,z,t)$, $f_x(x,y,z,t)$, ... are used.

    Density $\rho$: ``density`` if given, else $m / V$ if ``mass`` and ``volume`` are given,
    else the field $\rho(x, y, z, t)$.
    """

    def __init__(self, mass=None, volume=None, **kwargs):
        super().__init__(X, ("u", "v", "w"), ("f_x", "f_y", "f_z"), mass, volume, **kwargs)

    # ---- vector operators -------------------------------------------------

    def _vector(self, components):
        return np.array(components, dtype=object)

    def components(self, vec):
        return vec

    def gradient(self, f):
        r"""$\nabla f = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right]$."""
        return np.array(sp.derive_by_array(f, X), dtype=object)

    def divergence(self, vec):
        r"""$\nabla \cdot \mathbf{A} = \operatorname{tr}(\nabla \mathbf{A})$."""
        return np.trace(np.array(sp.derive_by_array(vec, X), dtype=object))

    def curl(self, vec):
        r"""$(\nabla \times \mathbf{A})_i = \varepsilon_{ijk} \frac{\partial A_k}{\partial x_j}$."""
        grad = sp.derive_by_array(vec, X)  # [j, k]
        return np.array(sp.tensorcontraction(sp.tensorproduct(EPSILON, grad), (1, 3), (2, 4)),
                        dtype=object)

    def dot(self, a, b):
        return a @ b

    # ---- momentum terms ---------------------------------------------------

    def time_derivative(self):
        r"""Local acceleration
        $\frac{\partial \mathbf{V}}{\partial t}
        = \left[ \frac{\partial u}{\partial t}, \frac{\partial v}{\partial t}, \frac{\partial w}{\partial t} \right]$.
        """
        # sp.diff directly on a numpy array silently returns zeros, so wrap in sp.Array.
        return np.array(sp.diff(sp.Array(self.velocity), t), dtype=object)

    def velocity_gradient(self):
        r"""Velocity gradient tensor $G_{ji} = \frac{\partial V_i}{\partial x_j}$,
        the 3D analogue of $\frac{\partial u}{\partial y}$.
        """
        return np.array(sp.derive_by_array(self.velocity, X), dtype=object)

    def convective_acceleration(self):
        r"""Convective acceleration
        $(\mathbf{V} \cdot \nabla) \mathbf{V}$, i.e. $\nabla V_i \cdot \mathbf{V}$ for each component.
        """
        return self.velocity @ self.velocity_gradient()

    def shear_stress(self, incompressible=None):
        r"""Newtonian stress tensor; ``incompressible`` overrides the instance flag.

        Incompressible: $\boldsymbol{\tau} = \mu \nabla \mathbf{V}$
        (reduces to $\tau = \mu \frac{\partial u}{\partial y}$ in 1D shear).

        General: $\boldsymbol{\tau} = \mu \left( \nabla \mathbf{V} + \nabla \mathbf{V}^{T} \right)
        - \frac{2}{3} \mu (\nabla \cdot \mathbf{V}) \mathbf{I}$.
        """
        if incompressible is None:
            incompressible = self.incompressible
        G = self.velocity_gradient()
        if incompressible:
            return self.mu * G
        return self.mu * (G + G.T) - sp.Rational(2, 3) * self.mu * np.trace(G) * np.eye(3, dtype=int)

    def viscous_term(self):
        r"""Viscous force $(\nabla \cdot \boldsymbol{\tau})_i = \frac{\partial \tau_{ji}}{\partial x_j}$.

        Incompressible: $\mu \nabla^2 \mathbf{V}$.
        General (constant $\mu$): $\mu \nabla^2 \mathbf{V} + \frac{\mu}{3} \nabla (\nabla \cdot \mathbf{V})$.
        """
        d_tau = sp.derive_by_array(sp.Array(self.shear_stress()), X)  # [k, j, i]
        return np.array(sp.tensorcontraction(d_tau, (0, 1)), dtype=object)

    def viscous_dissipation(self):
        r"""$\Phi = \tau_{ji} \frac{\partial V_i}{\partial x_j}$ with the full symmetric stress."""
        return np.sum(self.shear_stress(incompressible=False) * self.velocity_gradient())
