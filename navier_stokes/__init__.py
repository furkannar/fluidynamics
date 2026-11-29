r"""Symbolic 3D Navier-Stokes equations for a Newtonian fluid.

Momentum:

$$
\rho \left( \frac{\partial \mathbf{V}}{\partial t} + (\mathbf{V} \cdot \nabla) \mathbf{V} \right)
= -\nabla p + \nabla \cdot \boldsymbol{\tau} + \mathbf{f}
$$

Stress:

$$
\boldsymbol{\tau} =
\begin{cases}
\mu \nabla \mathbf{V} & \text{incompressible} \\
\mu \left( \nabla \mathbf{V} + \nabla \mathbf{V}^{T} \right)
- \frac{2}{3} \mu (\nabla \cdot \mathbf{V}) \mathbf{I} & \text{general}
\end{cases}
$$

Continuity:

$$
\nabla \cdot \mathbf{V} = 0 \quad \text{(incompressible)}, \qquad
\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{V}) = 0 \quad \text{(general)}
$$

Energy and ideal-gas equation of state (close the compressible system $\rho, \mathbf{V}, p, T$):

$$
\rho c_v \left( \frac{\partial T}{\partial t} + \mathbf{V} \cdot \nabla T \right)
= -p \nabla \cdot \mathbf{V} + \nabla \cdot (k \nabla T) + \Phi, \qquad p = \rho R T
$$

Derived: vorticity $\boldsymbol{\omega} = \nabla \times \mathbf{V}$, the pressure Poisson equation
and the Reynolds, Prandtl and Mach numbers.

Modules:

- ``base``: symbols, density $\rho$, the coordinate-independent equations and their
  finite-difference form (``discretize``)
- ``cartesian``: ``NavierStokes3D``, numpy arrays and explicit tensors
- ``curvilinear``: ``NavierStokesCurvilinear``, ``sympy.vector`` basis vectors
- ``export``: equations to LaTeX/text, fields to ``.npz``/``.csv``/PNG
"""
from .cartesian import NavierStokes3D
from .curvilinear import NavierStokesCurvilinear
from .base import MU, X, t, x, y, z

__all__ = ["NavierStokes3D", "NavierStokesCurvilinear", "MU", "X", "t", "x", "y", "z"]
