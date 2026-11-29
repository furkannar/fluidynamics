r"""Symbols, density and the coordinate-independent assembly of the equations."""
from abc import ABC, abstractmethod

import numpy as np
import sympy as sp

# Cartesian coordinates and time
x, y, z, t = sp.symbols("x y z t", real=True)
X = (x, y, z)

# Material constants: dynamic viscosity, specific heat at constant volume,
# thermal conductivity, specific gas constant
MU = sp.Symbol("mu", positive=True)
C_V = sp.Symbol("c_v", positive=True)
K = sp.Symbol("k", positive=True)
R_GAS = sp.Symbol("R", positive=True)


def resolve_density(args, mass=None, volume=None, density=None):
    r"""Density $\rho$ used by the equations.

    - ``density`` given: that expression, e.g. $\rho(x, y, z, t) = 1 + x^2 e^{-t}$
    - ``mass`` and ``volume`` given: the constant $\rho = m / V$
    - otherwise: the generic field $\rho(q_1, q_2, q_3, t)$ over ``args``
    """
    if density is not None:
        return density
    if mass is not None and volume is not None:
        return float(mass) / float(volume)
    return sp.Function("rho")(*args)


class NavierStokesBase(ABC):
    r"""Coordinate-independent form of the governing equations.

    Momentum:
    $\rho \left( \frac{\partial \mathbf{V}}{\partial t} + (\mathbf{V} \cdot \nabla) \mathbf{V} \right)
    = -\nabla p + \nabla \cdot \boldsymbol{\tau} + \mathbf{f}$

    Energy (internal energy $e = c_v T$):
    $\rho c_v \left( \frac{\partial T}{\partial t} + \mathbf{V} \cdot \nabla T \right)
    = -p \nabla \cdot \mathbf{V} + \nabla \cdot (k \nabla T) + \Phi$

    Ideal-gas equation of state: $p = \rho R T$

    Subclasses provide the vector operators ($\nabla$, $\nabla \cdot$, $\nabla \times$, $\cdot$)
    of their coordinate system and the tensor-valued terms.
    """

    def __init__(self, coords, velocity_names, force_names, mass=None, volume=None, mu=MU,
                 velocity=None, pressure=None, force=None, density=None, temperature=None,
                 incompressible=True, c_v=C_V, k=K, R=R_GAS):
        self.coords = tuple(coords)
        self.coord_names = [str(q).split(".")[-1] for q in self.coords]
        # Grid spacing $h_{q_i}$ per coordinate, used by ``discretize``
        self.spacing = {q: sp.Symbol(f"h_{n}", positive=True)
                        for q, n in zip(self.coords, self.coord_names)}
        args = (*self.coords, t)
        self.mu, self.c_v, self.k, self.R = mu, c_v, k, R
        self.incompressible = incompressible
        self.rho = resolve_density(args, mass, volume, density)

        if velocity is None:
            velocity = [sp.Function(n)(*args) for n in velocity_names]
        self.velocity = self._vector(velocity)

        self.p = sp.Function("p")(*args) if pressure is None else pressure
        self.T = sp.Function("T")(*args) if temperature is None else temperature

        if force is None:
            force = [sp.Function(n)(*args) for n in force_names]
        self.force = self._vector(force)

    # ---- coordinate system hooks ------------------------------------------

    @abstractmethod
    def _vector(self, components):
        r"""Vector with the given components along the basis vectors."""

    @abstractmethod
    def components(self, vec):
        r"""Components of ``vec`` along the basis vectors as a numpy array."""

    @abstractmethod
    def gradient(self, f):
        r"""$\nabla f$."""

    @abstractmethod
    def divergence(self, vec):
        r"""$\nabla \cdot \mathbf{A}$."""

    @abstractmethod
    def curl(self, vec):
        r"""$\nabla \times \mathbf{A}$."""

    @abstractmethod
    def dot(self, a, b):
        r"""$\mathbf{a} \cdot \mathbf{b}$."""

    @abstractmethod
    def time_derivative(self):
        r"""$\frac{\partial \mathbf{V}}{\partial t}$."""

    @abstractmethod
    def convective_acceleration(self):
        r"""$(\mathbf{V} \cdot \nabla) \mathbf{V}$."""

    @abstractmethod
    def viscous_term(self):
        r"""$\nabla \cdot \boldsymbol{\tau}$."""

    @abstractmethod
    def viscous_dissipation(self):
        r"""$\Phi = \boldsymbol{\tau} : \nabla \mathbf{V}$, always with the full symmetric stress
        $\boldsymbol{\tau} = \mu \left( \nabla \mathbf{V} + \nabla \mathbf{V}^{T} \right)
        - \frac{2}{3} \mu (\nabla \cdot \mathbf{V}) \mathbf{I}$.
        """

    # ---- momentum ---------------------------------------------------------

    def pressure_gradient(self):
        r"""$\nabla p$; in Cartesian coordinates $[p_x, p_y, p_z]$."""
        return self.gradient(self.p)

    def external_force(self):
        r"""Body force per unit volume $\mathbf{f}$."""
        return self.force

    def lhs(self):
        r"""$\rho \left( \frac{\partial \mathbf{V}}{\partial t} + (\mathbf{V} \cdot \nabla) \mathbf{V} \right)$."""
        return self.rho * (self.time_derivative() + self.convective_acceleration())

    def rhs(self):
        r"""$-\nabla p + \nabla \cdot \boldsymbol{\tau} + \mathbf{f}$."""
        return -self.pressure_gradient() + self.viscous_term() + self.external_force()

    def residual(self, simplify=True):
        r"""Momentum $\text{lhs} - \text{rhs}$ along each basis vector; zero for an exact solution."""
        r = self.components(self.lhs() - self.rhs())
        return np.array([sp.simplify(e) for e in r], dtype=object) if simplify else r

    def equations(self):
        r"""The three momentum equations (one per basis vector) as ``sympy.Eq`` objects."""
        return [sp.Eq(l, r, evaluate=False) for l, r in
                zip(self.components(self.lhs()), self.components(self.rhs()))]

    # ---- mass -------------------------------------------------------------

    def continuity(self):
        r"""$\nabla \cdot \mathbf{V}$ if incompressible, else
        $\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{V})$.
        """
        if self.incompressible:
            return self.divergence(self.velocity)
        return sp.diff(self.rho, t) + self.divergence(self.rho * self.velocity)

    # ---- energy and equation of state -------------------------------------

    def heat_conduction(self):
        r"""Fourier conduction $\nabla \cdot (k \nabla T)$."""
        return self.divergence(self.k * self.gradient(self.T))

    def energy_lhs(self):
        r"""$\rho c_v \left( \frac{\partial T}{\partial t} + \mathbf{V} \cdot \nabla T \right)$."""
        dT_dt = sp.diff(self.T, t) + self.dot(self.velocity, self.gradient(self.T))
        return self.rho * self.c_v * dT_dt

    def energy_rhs(self):
        r"""$-p \nabla \cdot \mathbf{V} + \nabla \cdot (k \nabla T) + \Phi$."""
        return (-self.p * self.divergence(self.velocity) + self.heat_conduction()
                + self.viscous_dissipation())

    def energy_equation(self):
        r"""Internal energy equation as a ``sympy.Eq``."""
        return sp.Eq(self.energy_lhs(), self.energy_rhs(), evaluate=False)

    def energy_residual(self, simplify=True):
        r"""Energy $\text{lhs} - \text{rhs}$; zero for an exact solution."""
        r = self.energy_lhs() - self.energy_rhs()
        return sp.simplify(r) if simplify else r

    def equation_of_state(self):
        r"""Ideal gas $p = \rho R T$, closing the compressible system
        $(\rho, \mathbf{V}, p, T)$: continuity, momentum, energy and this.
        """
        return sp.Eq(self.p, self.rho * self.R * self.T, evaluate=False)

    # ---- discrete form ----------------------------------------------------

    def discretize(self, expr, dt=None):
        r"""Finite-difference form of ``expr`` (expression, ``sympy.Eq`` or numpy array).

        Each unevaluated $\frac{\partial^n f}{\partial q^n}$ is replaced via
        ``sympy.Derivative.as_finite_difference`` on the centered stencil
        $q + j h_q$, $|j| \le \lceil n/2 \rceil$, with $h_q$ from ``self.spacing``:

        $$
        \frac{\partial f}{\partial q} \approx \frac{f(q + h_q) - f(q - h_q)}{2 h_q}, \qquad
        \frac{\partial^2 f}{\partial q^2} \approx \frac{f(q + h_q) - 2 f(q) + f(q - h_q)}{h_q^2}
        $$

        Mixed derivatives are differenced one coordinate at a time, e.g.
        $\frac{\partial^2 f}{\partial x \partial y} \approx
        \frac{f_{++} - f_{+-} - f_{-+} + f_{--}}{4 h_x h_y}$. Truncation error is
        $\mathcal{O}(h^2)$.

        Time: with ``dt`` = $\Delta t$, the forward difference
        $\frac{\partial f}{\partial t} \approx \frac{f(t + \Delta t) - f(t)}{\Delta t}$
        (explicit Euler, $\mathcal{O}(\Delta t)$); without it $\frac{\partial}{\partial t}$ is kept,
        giving the semi-discrete (method of lines) system $\frac{d \mathbf{u}_h}{dt} = \mathbf{F}_h(\mathbf{u}_h)$.

        Only derivatives of generic fields stay unevaluated; derivatives of concrete
        expressions (e.g. a given $\sin x \cos y$) are already exact and left as they are.
        """
        if isinstance(expr, np.ndarray):
            flat = [self.discretize(e, dt) for e in expr.ravel()]
            return np.array(flat, dtype=object).reshape(expr.shape)
        if isinstance(expr, sp.Eq):
            return sp.Eq(self.discretize(expr.lhs, dt), self.discretize(expr.rhs, dt),
                         evaluate=False)

        steps = dict(self.spacing)
        if dt is not None:
            steps[t] = dt

        def stencil(q, n):
            if q == t:
                return [t + j * dt for j in range(n + 1)]
            m = (n + 1) // 2
            return [q + j * steps[q] for j in range(-m, m + 1)]

        def finite_difference(d):
            for q, n in d.variable_count:
                if q in steps:
                    points = stencil(q, n)
                    d = d.replace(lambda e: isinstance(e, sp.Derivative) and q in e.variables,
                                  lambda e: e.as_finite_difference(points, wrt=q))
            return d

        return sp.sympify(expr).replace(lambda e: isinstance(e, sp.Derivative), finite_difference)

    # ---- derived equations ------------------------------------------------

    def vorticity(self):
        r"""Vorticity $\boldsymbol{\omega} = \nabla \times \mathbf{V}$."""
        return self.curl(self.velocity)

    def pressure_poisson(self):
        r"""Pressure Poisson equation, the divergence of the momentum equation for
        incompressible flow with constant $\rho$ and $\mu$:

        $\nabla^2 p = \nabla \cdot \mathbf{f} - \rho \nabla \cdot \left[ (\mathbf{V} \cdot \nabla) \mathbf{V} \right]$
        """
        laplacian_p = self.divergence(self.gradient(self.p))
        source = (self.divergence(self.force)
                  - self.rho * self.divergence(self.convective_acceleration()))
        return sp.Eq(laplacian_p, source, evaluate=False)

    def dimensionless_numbers(self, U, L, T_ref=None):
        r"""Characteristic numbers for velocity scale $U$, length scale $L$, temperature $T_\text{ref}$.

        - Reynolds $\mathrm{Re} = \frac{\rho U L}{\mu}$
        - Prandtl $\mathrm{Pr} = \frac{\mu c_p}{k}$ with $c_p = c_v + R$
        - Mach $\mathrm{Ma} = \frac{U}{\sqrt{\gamma R T_\text{ref}}}$ with $\gamma = c_p / c_v$
        """
        c_p = self.c_v + self.R
        numbers = {"Re": self.rho * U * L / self.mu, "Pr": self.mu * c_p / self.k}
        if T_ref is not None:
            numbers["Ma"] = U / sp.sqrt(c_p / self.c_v * self.R * T_ref)
        return numbers
