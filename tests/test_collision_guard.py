import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.io import read

from sella import Sella


class _Bond(Calculator):
    """Harmonic bond with a deliberately short equilibrium distance."""

    implemented_properties = ['energy', 'forces']

    def __init__(self, target):
        super().__init__()
        self.target = target
        self.distances = []

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.get_distance(0, 1)
        self.distances.append(d)
        g = d - self.target
        self.results = dict(energy=0.5 * g**2,
                            forces=np.array([[g, 0., 0.], [-g, 0., 0.]]))


def _pair(formula, start, target):
    return Atoms(formula, positions=[[0, 0, 0], [start, 0, 0]],
                 calculator=_Bond(target))


@pytest.mark.parametrize("formula,start,target", [
    ("H2", 0.65, 0.45),  # Absolute cutoff
    ("C2", 0.76, 0.56),  # Covalent-radius cutoff
])
def test_collision_is_backtracked_before_evaluation(formula, start, target,
                                                   tmp_path):
    atoms = _pair(formula, start, target)
    path = str(tmp_path / "steps.traj")
    opt = Sella(atoms, order=0, internal=True, H0=np.eye(1), delta0=0.3,
                trajectory=path, logfile=None)
    assert not opt.run(fmax=1e-6, steps=1)
    opt.close()

    accepted = (start + target) / 2
    assert opt.nsteps == 1
    assert opt.pes.neval == 2
    assert atoms.calc.distances == pytest.approx([start, accepted])
    frames = read(path, index=":")
    assert [a.get_distance(0, 1) for a in frames] == pytest.approx(
        [start, accepted]
    )
    # The accepted displacement must drive the trust and secant updates.
    assert opt.rho == pytest.approx(1.)
    assert opt.delta == pytest.approx(opt.sigma_inc * (start - accepted))
    np.testing.assert_allclose(opt.pes.H.asarray(), np.eye(1))


def test_existing_short_contact_can_relax():
    atoms = _pair("H2", 0.45, 0.49)
    opt = Sella(atoms, order=0, internal=True, H0=np.eye(1), logfile=None)
    assert opt.run(fmax=1e-6, steps=1)
    assert atoms.calc.distances == pytest.approx([0.45, 0.49])


def test_existing_contact_does_not_mask_a_new_one(monkeypatch):
    atoms = Atoms("H3", positions=[[0., 0., 0.], [0.45, 0., 0.],
                                  [0.45, 0.8, 0.]])
    opt = Sella(atoms, order=0, internal=True, logfile=None)
    pes = opt.pes
    x0 = pes.get_x()

    def trial(target):
        atoms.positions[2, 1] -= target[0] - x0[0]
        return target

    monkeypatch.setattr(pes, "set_x", trial)
    result = pes._apply_step(x0, np.full_like(x0, 0.5))
    np.testing.assert_allclose(result, x0 + 0.25)
    assert atoms.get_distance(1, 2) == pytest.approx(0.55)


@pytest.mark.parametrize("order, periodic", [(1, False), (0, True)])
def test_other_internal_steps_are_unchanged(order, periodic):
    atoms = _pair("H2", 0.65, 0.45)
    atoms.set_cell([6.] * 3)
    atoms.pbc = periodic
    opt = Sella(atoms, order=order, internal=True, logfile=None)
    opt.pes.kick(np.array([-0.2]))
    assert atoms.calc.distances == pytest.approx([0.65, 0.45])


def test_opt_out_survives_rebuild():
    atoms = _pair("H2", 0.65, 0.45)
    opt = Sella(atoms, order=0, internal=True, delta0=0.3,
                guard_collisions=False, logfile=None)
    opt._rebuild_after_bad_internals()
    opt.pes.set_H(np.eye(1))
    assert opt.run(fmax=1e-6, steps=1)
    assert atoms.calc.distances == pytest.approx([0.65, 0.45])


def test_failed_retries_restore_atoms_and_dummies(monkeypatch):
    atoms = molecule("CO2")
    atoms.calc = EMT()
    opt = Sella(atoms, order=0, internal=True, logfile=None)
    pes = opt.pes
    pos, dpos = pes.apos, pes.dpos
    assert len(dpos) == 1
    attempts = []

    def collide(target):
        np.testing.assert_array_equal(pes.apos, pos)
        np.testing.assert_array_equal(pes.dpos, dpos)
        attempts.append(target)
        atoms.positions[1] = atoms.positions[2]
        pes.dummies.positions += 0.1

    monkeypatch.setattr(pes, "set_x", collide)
    with pytest.raises(RuntimeError, match="collision"):
        opt.run(fmax=0., steps=1)
    assert len(attempts) == 11
    assert opt.nsteps == 0
    assert pes.neval == 1
    np.testing.assert_array_equal(pes.apos, pos)
    np.testing.assert_array_equal(pes.dpos, dpos)


def test_back_transform_failure_restores_positions(monkeypatch):
    atoms = _pair("H2", 0.65, 0.45)
    opt = Sella(atoms, order=0, internal=True, logfile=None)
    pos = atoms.positions.copy()

    def fail(target):
        atoms.positions[1, 0] = 0.2
        raise RuntimeError("integration failed")

    monkeypatch.setattr(opt.pes, "set_x", fail)
    with pytest.raises(RuntimeError, match="integration failed"):
        opt.run(steps=1)
    np.testing.assert_array_equal(atoms.positions, pos)
