r"""Navier-Stokes equations in orthogonal curvilinear coordinates via ``sympy.vector``."""
import numpy as np
import sympy as sp
from sympy.vector import CoordSys3D, Vector
from sympy.vector import curl as vector_curl
from sympy.vector import divergence as vector_divergence
from sympy.vector import gradient as vector_gradient

from .base import NavierStokesBase, t


class NavierStokesCurvilinear(NavierStokesBase):
    r"""Navier-Stokes equations in orthogonal coordinates via ``sympy.vector``.

    ``system`` is ``"cartesian"`` $(x, y, z)$, ``"cylindrical"`` $(r, \theta, z)$ or
    ``"spherical"`` $(r, \theta, \phi)$, with unit basis vectors
    $\hat{\mathbf{e}}_{q_1}, \hat{\mathbf{e}}_{q_2}, \hat{\mathbf{e}}_{q_3}$ available as ``self.basis``.
    ``velocity`` and ``force`` are component triples along those basis vectors, written
    in terms of ``self.coords`` and ``t``.

    The scale factors of the basis are handled by ``sympy.vector``'s gradient, divergence
    and curl. Tensor-valued terms are expressed through vector identities, which hold in any
    orthogonal system (constant $\mu$ assumed):

    $$
    (\mathbf{V} \cdot \nabla) \mathbf{V} = \nabla \left( \tfrac{1}{2} |\mathbf{V}|^2 \right)
    - \mathbf{V} \times (\nabla \times \mathbf{V})
    $$

    $$
    \nabla \cdot \boldsymbol{\tau} =
    \begin{cases}
    \mu \left[ \nabla (\nabla \cdot \mathbf{V}) - \nabla \times \nabla \times \mathbf{V} \right]
    = \mu \nabla^2 \mathbf{V} & \text{incompressible} \\
    \frac{4}{3} \mu \nabla (\nabla \cdot \mathbf{V}) - \mu \nabla \times \nabla \times \mathbf{V}
    & \text{general}
    \end{cases}
    $$

    $$
    \Phi = \mu \left[ |\boldsymbol{\omega}|^2 + 2 \nabla \cdot \left( (\mathbf{V} \cdot \nabla) \mathbf{V} \right)
    - 2 \mathbf{V} \cdot \nabla (\nabla \cdot \mathbf{V}) \right] - \frac{2}{3} \mu (\nabla \cdot \mathbf{V})^2
    $$
    """

    _NAMES = {
        "cartesian": ("x", "y", "z"),
        "cylindrical": ("r", "theta", "z"),
        "spherical": ("r", "theta", "phi"),
    }

    def __init__(self, system="cylindrical", mass=None, volume=None, **kwargs):
        names = self._NAMES[system]
        self.system = system
        self.C = CoordSys3D("C", transformation=system, variable_names=names,
                            vector_names=tuple(f"e_{n}" for n in names))
        self.basis = self.C.base_vectors()
        super().__init__(self.C.base_scalars(), [f"u_{n}" for n in names],
                         [f"f_{n}" for n in names], mass, volume, **kwargs)

    # ---- vector operators -------------------------------------------------

    def _vector(self, components):
        r"""$\sum_i c_i \hat{\mathbf{e}}_i$."""
        return sum((c * e for c, e in zip(components, self.basis)), Vector.zero)

    def components(self, vec):
        r"""Components of ``vec`` along $\hat{\mathbf{e}}_{q_1}, \hat{\mathbf{e}}_{q_2}, \hat{\mathbf{e}}_{q_3}$."""
        return np.array(list(vec.to_matrix(self.C)), dtype=object)

    def gradient(self, f):
        r"""$\nabla f$ with scale factors, e.g. $\frac{1}{r} \frac{\partial f}{\partial \theta}$."""
        return vector_gradient(f)

    def divergence(self, vec):
        return vector_divergence(vec)

    def curl(self, vec):
        return vector_curl(vec)

    def dot(self, a, b):
        return a.dot(b)

    # ---- momentum terms ---------------------------------------------------

    def time_derivative(self):
        r"""$\frac{\partial \mathbf{V}}{\partial t}$; the basis vectors do not depend on $t$."""
        return self.velocity.diff(t)

    def convective_acceleration(self):
        r"""$(\mathbf{V} \cdot \nabla) \mathbf{V} = \nabla \left( \tfrac{1}{2} |\mathbf{V}|^2 \right)
        - \mathbf{V} \times (\nabla \times \mathbf{V})$.
        """
        V = self.velocity
        return self.gradient(V.dot(V) / 2) - V.cross(self.curl(V))

    def viscous_term(self):
        r"""$\nabla \cdot \boldsymbol{\tau}$: $\mu \nabla^2 \mathbf{V}$ if incompressible, else
        $\frac{4}{3} \mu \nabla (\nabla \cdot \mathbf{V}) - \mu \nabla \times \nabla \times \mathbf{V}$.
        """
        V = self.velocity
        grad_div = self.gradient(self.divergence(V))
        curl_curl = self.curl(self.curl(V))
        if self.incompressible:
            return self.mu * (grad_div - curl_curl)
        return sp.Rational(4, 3) * self.mu * grad_div - self.mu * curl_curl

    def viscous_dissipation(self):
        r"""$\Phi = \mu \left[ |\boldsymbol{\omega}|^2 + 2 \nabla \cdot \left( (\mathbf{V} \cdot \nabla) \mathbf{V} \right)
        - 2 \mathbf{V} \cdot \nabla (\nabla \cdot \mathbf{V}) \right] - \frac{2}{3} \mu (\nabla \cdot \mathbf{V})^2$.
        """
        V = self.velocity
        omega = self.curl(V)
        div_v = self.divergence(V)
        strain = (omega.dot(omega) + 2 * self.divergence(self.convective_acceleration())
                  - 2 * V.dot(self.gradient(div_v)))
        return self.mu * strain - sp.Rational(2, 3) * self.mu * div_v**2
