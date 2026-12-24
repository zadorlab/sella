import warnings
from typing import Optional, Union, Dict, Any

import numpy as np
from scipy.linalg import eigh

from ase import Atoms
from ase.io.trajectory import Trajectory, TrajectoryWriter
from ase.optimize.optimize import Optimizer

from sella._ase_compat import disable_logfile_if_none
from sella.peswrapper import PES, _rigid_motion_nullspace
from .restricted_step import IRCTrustRegion
from .stepper import QuasiNewtonIRC


class IRCInnerLoopConvergenceFailure(RuntimeError):
    pass


class IRC(Optimizer):
    def __init__(
        self,
        atoms: Atoms,
        logfile: str = '-',
        trajectory: Optional[Union[str, TrajectoryWriter]] = None,
        master: Optional[bool] = None,
        ninner_iter: int = 10,
        irctol: float = 1e-2,
        dx: float = 0.1,
        eta: float = 1e-4,
        gamma: float = 0.1,
        peskwargs: Optional[Dict[str, Any]] = None,
        keep_going: bool = False,
        **kwargs
    ):
        Optimizer.__init__(
            self,
            atoms,
            restart=None,
            logfile=logfile,
            trajectory=trajectory,
            master=master,
        )
        disable_logfile_if_none(self, logfile)
        self.ninner_iter = ninner_iter
        self.irctol = irctol
        self.dx = dx
        if peskwargs is None:
            self.peskwargs = dict(gamma=gamma)
        else:
            self.peskwargs = peskwargs

        if 'masses' not in self.atoms.arrays:
            try:
                self.atoms.set_masses('most_common')
            except ValueError:
                warnings.warn("The version of ASE that is installed does not "
                              "contain the most common isotope masses, so "
                              "Earth-abundance-averaged masses will be used "
                              "instead!")
                self.atoms.set_masses('defaults')

        self.sqrtm = np.repeat(np.sqrt(self.atoms.get_masses()), 3)

        self.pes = PES(atoms, eta=eta, proj_trans=False, proj_rot=False,
                       **kwargs)

        self.lastrun = None
        self.x0 = self.pes.get_x().copy()
        self.v0ts: Optional[np.ndarray] = None
        self.H0: Optional[np.ndarray] = None
        self.peslast = None
        self.xi = 1.
        self.first = True
        self.keep_going = keep_going

    def irun(
        self,
        fmax: float = 0.05,
        fmax_inner: float = 0.01,
        steps: Optional[int] = None,
        direction: str = 'forward',
    ):
        """Follow one branch from a saddle with a negative Hessian mode.

        The initial iterative diagonalization can explore up to all free
        vibrational directions if it finds only stable modes. Set
        ``maxiter`` in ``peskwargs`` to limit the iterative search.
        If no negative mode is found, raise RuntimeError before stepping.
        """
        if direction not in ['forward', 'reverse']:
            raise ValueError('direction must be one of "forward" or '
                             '"reverse"!')

        if self.v0ts is None:
            # A stable initial mode can return to the saddle on the first
            # corrector step and spuriously satisfy the convergence test.
            basis = self._vibrational_basis(mass_weighted=True)
            if not basis.shape[1]:
                raise RuntimeError("No free coordinates to find a negative mode.")
            self.pes.kick(0, True, require_negative=True, search_basis=basis,
                          **self.peskwargs)
            self.H0 = self.pes.get_H().asarray().copy()
            restricted = self.pes.get_HL_projected(basis).asarray()
            weighted = self.sqrtm[:, None] * basis
            evals, vecs = eigh(restricted, weighted.T @ weighted)
            if evals[0] >= 0:
                raise RuntimeError(
                    "IRC requires a negative mode in the initial Hessian."
                )
            self.v0ts = self.dx * (basis @ vecs[:, 0])

            # force v0ts to be the direction where the first component
            # whose magnitude is not numerically zero relative to the
            # largest one is positive. Components of constrained atoms can
            # be residue, which must not decide the sign. On a small FixAtoms
            # slab that residue was about 1e-9 Angstrom against a largest
            # component of about 3e-3 Angstrom, so 1e-3 of the largest
            # component is well above it there; this is not a guarantee for
            # arbitrary force noise.
            v0abs = np.abs(self.v0ts)
            first = np.flatnonzero(v0abs > 1e-3 * v0abs.max())[0]
            if self.v0ts[first] < 0:
                self.v0ts *= -1

            self.pescurr = self.pes.curr.copy()
            self.peslast = self.pes.last.copy()
        else:
            # Or, restore from last diagonalization for new direction
            self.pes.set_x(self.x0)
            self.pes.curr = self.pescurr.copy()
            self.pes.last = self.peslast.copy()
            self.pes.set_H(self.H0.copy(), initialized=True)

        if direction == 'forward':
            self.d1 = self.v0ts.copy()
        elif direction == 'reverse':
            self.d1 = -self.v0ts.copy()

        self.first = True
        self.fmax_inner = min(fmax, fmax_inner)
        return Optimizer.irun(self, fmax, steps)

    def run(self, *args, **kwargs):
        for converged in self.irun(*args, **kwargs):
            pass
        return converged

    def _vibrational_basis(self, mass_weighted=False):
        """Return Cartesian directions orthogonal to allowed rigid motions.

        Use mass orthogonality for the initial IRC displacement.
        Curvature signs at an endpoint need only the Euclidean basis.
        """
        if len(self.atoms) == 1:
            # Single-particle model potentials have no internal vibrations.
            return self.pes.get_Ufree()
        normals = self.pes.get_Ucons()
        if self.atoms.pbc.any():
            # Rotating the atoms relative to a fixed cell can change E.
            n = len(self.atoms)
            rigid = np.tile(np.eye(3), (n, 1)) / np.sqrt(n)
        else:
            rigid = _rigid_motion_nullspace(self.atoms.positions)

        if normals.shape[1]:
            # Only remove rigid motions that satisfy the constraints.
            # Projecting a translation onto the free atoms, for example,
            # could remove a bond stretch relative to a frozen atom.
            overlap = normals.T @ rigid
            # Keep the complete right basis without constructing a large
            # square left basis when there are many constraints.
            _, s, vt = np.linalg.svd(
                overlap, full_matrices=overlap.shape[0] < overlap.shape[1]
            )
            # Both bases are orthonormal, so use an absolute rank cutoff
            # even when every overlap is roundoff.
            rigid = rigid @ vt[np.count_nonzero(s > 1e-10):].T
        if not rigid.shape[1]:
            return self.pes.get_Ufree()
        if mass_weighted:
            # In Cartesian variables u, remove rigid modes r by u.T M r = 0.
            rigid = self.sqrtm[:, None] ** 2 * rigid
        excluded = np.column_stack((normals, rigid))
        Q, _ = np.linalg.qr(excluded, mode='complete')
        return Q[:, excluded.shape[1]:]

    def step(self):
        if self.first:
            self.pes.kick(self.d1)
            self.first = False
        for n in range(self.ninner_iter):
            s, smag = IRCTrustRegion(
                self.pes,
                0,
                self.dx,
                method=QuasiNewtonIRC,
                sqrtm=self.sqrtm,
                d1=self.d1,
                W=self.get_W(),
            ).get_s()

            bound_clip = abs(smag - self.dx) < 1e-8
            self.d1 += s

            self.pes.kick(s)
            g1 = -self.pes.get_projected_forces().ravel()

            d1m = self.d1 * self.sqrtm
            d1m /= np.linalg.norm(d1m)
            g1m = g1 / self.sqrtm

            g1m_proj = g1m - d1m * (d1m @ g1m)
            fmax = np.linalg.norm(
                (g1m_proj * self.sqrtm).reshape((-1, 3)), axis=1
            ).max()

            if bound_clip and fmax < self.fmax_inner:
                break
            elif self.converged():
                break
        else:
            if self.keep_going:
                warnings.warn(
                    'IRC inner loop failed to converge! The trajectory is no '
                    'longer a trustworthy IRC.'
                )
            else:
                raise IRCInnerLoopConvergenceFailure

        self.d1 *= 0.

    def converged(self, forces=None):
        """Require small forces and positive vibrational curvature."""
        if self.first or not self.pes.converged(self.fmax)[0]:
            return False
        # The signs of near-zero rigid eigenvalues are numerically arbitrary.
        basis = self._vibrational_basis()
        if not basis.shape[1]:
            # Every allowed motion is rigid.
            return True
        evals = self.pes.get_HL_projected(basis).evals
        return evals is not None and evals[0] > 0

    def gradient_converged(self, gradient=None):
        # ASE >= 3.28's Optimizer.irun checks gradient_converged() rather than
        # converged(); route it through converged() so the first-step guard
        # (self.first) and the eigenvalue check still apply. Without this, an
        # IRC started from a TS with |F| < fmax "converges" before the first
        # step, never applies the initial displacement, and returns 0 steps.
        return self.converged()

    def log(self, gradient=None):
        """Log forces after projecting out Sella-owned constraints."""
        projected_gradient = -self.pes.get_projected_forces().ravel()
        return super().log(projected_gradient)

    def get_W(self):
        return np.diag(1. / np.sqrt(np.repeat(self.atoms.get_masses(), 3)))
