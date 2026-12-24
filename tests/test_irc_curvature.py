"""Curvature checks at force-converged IRC endpoints."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from sella import Constraints, IRC


class _DoubleWell(Calculator):
    """Bond potential with a saddle at 1 Å and minima at 0.75 and 1.25 Å."""

    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        r = atoms.positions[1] - atoms.positions[0]
        d = np.linalg.norm(r)
        q = d - 1.
        g = 4 * q * (q**2 - 0.25**2) * r / d
        self.results = dict(energy=(q**2 - 0.25**2)**2,
                            forces=np.stack((g, -g)))


def test_irc_stops_in_both_wells_with_noisy_rigid_modes():
    def hessian(atoms):
        # Perturb the exact saddle Hessian to mimic numerical noise.
        b = np.array([-1., 0., 0., 1., 0., 0.])
        return -0.25 * np.outer(b, b) - 1e-5 * np.eye(6)

    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]],
                  calculator=_DoubleWell())
    irc = IRC(atoms, dx=0.05, hessian_function=hessian, logfile=None)
    distances = []
    for direction in ("forward", "reverse"):
        assert irc.run(direction=direction, fmax=1e-3, steps=20)
        assert irc.pes.H.evals[0] < 0
        distances.append(atoms.get_distance(0, 1))
    np.testing.assert_allclose(sorted(distances), [0.75, 1.25], atol=0.002)


def _endpoint(atoms, hessian, forces=None, constraints=None):
    if forces is None:
        forces = np.zeros_like(atoms.positions)
    atoms.calc = SinglePointCalculator(atoms, energy=0., forces=forces)
    irc = IRC(atoms, constraints=constraints, logfile=None)
    irc.fmax = 0.01
    irc.first = False
    irc.pes.set_H(hessian)
    return irc


@pytest.mark.parametrize("name", ["H2O", "CO2"])
def test_irc_ignores_rigid_curvature_at_minimum(name):
    atoms = molecule(name)
    rel = atoms.positions - atoms.positions.mean(axis=0)
    # Give a translation and a rotation small negative curvature.
    H = np.eye(3 * len(atoms))
    for v in (np.tile([1., 0., 0.], len(atoms)),
              np.cross([1., 0., 0.], rel).ravel()):
        H -= 1.0001 * np.outer(v, v) / (v @ v)
    assert _endpoint(atoms, H).converged()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_linear_molecule_retains_both_bending_modes(axis):
    atoms = Atoms("OCO", positions=np.outer([-1.2, 0., 1.2], np.eye(3)[axis]))
    for i in range(3):
        if i == axis:
            continue
        bend = np.outer([1., -2., 1.], np.eye(3)[i]).ravel()
        H = np.eye(9) - 1.000001 * np.outer(bend, bend) / (bend @ bend)
        assert not _endpoint(atoms, H).converged()


def test_frozen_atom_leaves_a_physical_stretch():
    atoms = Atoms("HH", positions=[[0., 0., 0.], [1., 0., 0.]],
                  constraint=FixAtoms([0]))
    H = np.diag([-1., -1., -1., 1., -1e-5, -1e-5])
    assert _endpoint(atoms, H).converged()
    H[3, 3] = -1e-6
    assert not _endpoint(atoms, H).converged()


def test_periodic_rotation_is_not_a_rigid_zero_mode():
    atoms = Atoms("HH", positions=[[0., 0., 0.], [1., 0., 0.]],
                  cell=[4., 4., 4.], pbc=True)
    translation = np.array([1., 0., 0., 1., 0., 0.])
    rotation = np.array([0., 1., 0., 0., -1., 0.])
    H = np.eye(6) - 0.50001 * np.outer(translation, translation)
    assert _endpoint(atoms, H).converged()
    H -= np.outer(rotation, rotation)
    assert not _endpoint(atoms, H).converged()


def test_force_criterion_still_required():
    atoms = molecule('H2O')
    assert not _endpoint(atoms, np.eye(9), np.ones((3, 3))).converged()


def test_single_particle_retains_external_curvature():
    assert not _endpoint(Atoms("H"), np.diag([-0.1, 1., 1.])).converged()


def test_constrained_endpoint_uses_lagrangian_curvature():
    atoms = Atoms("H3", positions=[[-0.5, 0., 0.], [0.5, 0., 0.],
                                   [0., 2., 0.]])
    cons = Constraints(atoms)
    cons.fix_bond((0, 1))
    # This force is entirely normal to the constraint. Its multiplier
    # contributes negative curvature for bending the fixed bond.
    forces = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]])
    irc = _endpoint(atoms, 0.1 * np.eye(9), forces, cons)
    assert irc.pes.converged(irc.fmax)[0]
    assert irc._vibrational_basis().shape == (9, 2)
    assert not irc.converged()


def test_mass_orthogonal_basis_preserves_allowed_stretch():
    atoms = Atoms("HF", positions=[[0., 0., 0.], [1., 0., 0.]])
    irc = IRC(atoms, logfile=None)
    basis = irc._vibrational_basis(mass_weighted=True)
    assert basis.shape == (6, 1)
    np.testing.assert_allclose(
        atoms.get_masses() @ basis.reshape(2, 3), 0., atol=1e-12
    )
