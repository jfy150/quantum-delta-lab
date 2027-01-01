"""Attractive delta potential and a finite rectangular-well approximation.

Natural units (hbar=1) are the default; all functions accept physical parameters.
The finite-difference Hamiltonian uses Dirichlet boundaries, and a cell-averaged
well preserves the integrated potential even when its edges fall between nodes.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh_tridiagonal


@dataclass(frozen=True)
class BoundState:
    x: np.ndarray
    potential: np.ndarray
    psi: np.ndarray
    energy: float
    dx: float
    half_width: float
    box_half_width: float


def _validate(alpha, mass, hbar):
    if not all(np.isfinite(v) and v > 0 for v in (alpha, mass, hbar)):
        raise ValueError("alpha, mass and hbar must be finite and positive")


def exact_energy(alpha: float, mass: float = 1., hbar: float = 1.) -> float:
    _validate(alpha, mass, hbar)
    return -mass * alpha**2 / (2 * hbar**2)


def exact_wavefunction(x, alpha: float, mass: float = 1., hbar: float = 1.):
    _validate(alpha, mass, hbar)
    kappa = mass * alpha / hbar**2
    return np.sqrt(kappa) * np.exp(-kappa * np.abs(x))


def required_jump(psi0: float, alpha: float, mass: float = 1., hbar: float = 1.) -> float:
    _validate(alpha, mass, hbar)
    return -2 * mass * alpha * psi0 / hbar**2


def trial_jump(energy: float, mass: float = 1., hbar: float = 1.):
    """One-sided derivative jump for an unnormalized trial psi with psi(0)=1."""
    _validate(1., mass, hbar)
    if not np.isfinite(energy) or energy >= 0:
        raise ValueError("Choose a negative trial energy")
    kappa = np.sqrt(-2 * mass * energy) / hbar
    return -2 * kappa


def solve_well(alpha: float, epsilon: float, mass: float = 1., hbar: float = 1.,
               cells_per_half_width: int = 18) -> BoundState:
    """Compute the ground state of V=-alpha/(2 epsilon) inside |x|<epsilon.

    The box extends by eight exact-delta decay lengths outside the well.
    An odd count of interior nodes ensures x=0 is sampled. The mesh resolves
    epsilon and the delta localization length; refinements are configurable.
    """
    _validate(alpha, mass, hbar)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not isinstance(cells_per_half_width, (int, np.integer)) or cells_per_half_width < 4:
        raise ValueError("resolution must be an integer >= 4")
    kappa = mass * alpha / hbar**2
    # A shallow, wide well may have a much longer tail than the exact delta.
    half_box = epsilon + max(8 / kappa, 8 * np.sqrt(epsilon / kappa))
    max_dx = min(epsilon / cells_per_half_width, 0.025 / kappa)
    intervals = int(2 * np.ceil(half_box / max_dx))
    if intervals > 250_000:
        raise ValueError("Grid too large; increase epsilon or reduce resolution")
    x = np.linspace(-half_box, half_box, intervals + 1)
    dx = float(x[1] - x[0])
    interior = x[1:-1]
    # Integrate the rectangular potential over each grid cell.
    overlap = np.maximum(0., np.minimum(interior + dx / 2, epsilon)
                        - np.maximum(interior - dx / 2, -epsilon))
    v = -alpha * overlap / (2 * epsilon * dx)
    t = hbar**2 / (2 * mass * dx**2)
    energies, states = eigh_tridiagonal(2 * t + v,
                                      np.full(len(v) - 1, -t),
                                      select="i", select_range=(0, 0))
    psi = np.pad(states[:, 0] / np.sqrt(dx), (1, 1))
    if psi[len(psi) // 2] < 0:
        psi = -psi
    return BoundState(x=x, potential=np.pad(v, (1, 1)), psi=psi,
                      energy=float(energies[0]), dx=dx, half_width=epsilon,
                      box_half_width=half_box)


def finite_jump(state: BoundState, alpha: float, mass: float = 1., hbar: float = 1.):
    """Approximate change in slope across the well, using interpolated slopes."""
    slopes = np.gradient(state.psi, state.dx, edge_order=2)
    left = float(np.interp(-state.half_width, state.x, slopes))
    right = float(np.interp(state.half_width, state.x, slopes))
    return left, right, right-left, required_jump(
        float(state.psi[len(state.psi)//2]), alpha, mass, hbar)
