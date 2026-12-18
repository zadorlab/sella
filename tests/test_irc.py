import numpy as np
import pytest

from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms

from sella import Constraints, IRC


# A first-order saddle of the 6-atom Lennard-Jones cluster (one imaginary mode).
_LJ6_TS = [[-0.819098, -0.456198, -0.221436], [0.233188, -0.375765, -0.567537],
           [-0.259168, 0.501054, -0.063452], [-0.504031, -0.163298, 0.804587],
           [0.800850, 0.577070, -0.410659], [0.548259, -0.082862, 0.458498]]


class _SaddleWithFrozenForce(Calculator):
    """Quadratic saddle with a nonzero force on the frozen atom."""

    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions.ravel()
        curvature = np.ones_like(x)
        curvature[3] = -1.0
        gradient = curvature * x
        gradient[0] += 1.0
        self.results = {
            'energy': 0.5 * np.dot(curvature * x, x) + x[0],
            'forces': -gradient.reshape((-1, 3)),
        }


def _ts():
    atoms = Atoms('Ar6', positions=_LJ6_TS)
    atoms.calc = LennardJones(sigma=1.0, epsilon=1.0, rc=3.0)
    return atoms


def test_irc_peskwargs_preserved():
    """A non-None peskwargs must be stored.

    Regression: self.peskwargs used to be assigned only in the
    ``if peskwargs is None`` branch, so passing an explicit peskwargs left
    the attribute unset and irun() crashed with AttributeError.
    """
    atoms = molecule('H2O')
    atoms.calc = LennardJones()
    opt = IRC(atoms, peskwargs={'gamma': 0.2}, logfile=None)
    assert opt.peskwargs == {'gamma': 0.2}


def test_irc_default_peskwargs():
    """The default path still derives peskwargs from gamma."""
    atoms = molecule('H2O')
    atoms.calc = LennardJones()
    opt = IRC(atoms, gamma=0.3, logfile=None)
    assert opt.peskwargs == {'gamma': 0.3}


class _Quadratic(Calculator):
    implemented_properties = ['energy', 'forces']

    def __init__(self, curvature):
        super().__init__()
        self.curvature = np.asarray(curvature)

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions.ravel()
        gradient = self.curvature * x
        self.results = {
            'energy': 0.5 * (gradient @ x),
            'forces': -gradient.reshape((-1, 3)),
        }


def test_irc_finds_unstable_mode_after_positive_ritz_convergence():
    # At gamma=0.4 the starting vector meets the residual tolerance in
    # the stable xy plane. The unstable direction is along z.
    atoms = Atoms('H', calculator=_Quadratic([2., 3., -0.5]))
    irc = IRC(atoms, gamma=0.4, v0=np.array([1., 1., 0.]), logfile=None)
    ends = []
    for direction in ('forward', 'reverse'):
        assert not irc.run(direction=direction, fmax=1e-3, steps=1)
        assert np.linalg.eigvalsh(irc.H0)[0] == pytest.approx(-0.5)
        ends.append(atoms.positions[0].copy())
    assert abs(ends[0][2]) == pytest.approx(irc.dx / irc.sqrtm[2])
    np.testing.assert_allclose(ends[0], -ends[1], atol=1e-10)


@pytest.mark.parametrize('gamma', [0.4, 0.0])
def test_irc_rejects_minimum_before_displacement(gamma):
    atoms = Atoms('H', calculator=_Quadratic([2., 3., 4.]))
    irc = IRC(atoms, gamma=gamma, logfile=None)
    with pytest.raises(RuntimeError, match="negative"):
        irc.run(steps=1)
    assert irc.nsteps == 0
    assert irc.v0ts is None
    np.testing.assert_array_equal(atoms.positions, np.zeros((1, 3)))


def test_irc_rejects_positive_supplied_hessian():
    atoms = Atoms('H', calculator=_Quadratic([2., 3., 4.]))
    irc = IRC(atoms, hessian_function=lambda _: np.diag([2., 3., 4.]),
              logfile=None)
    with pytest.raises(RuntimeError, match="negative"):
        irc.run(steps=1)
    assert irc.pes.neval == 1
    assert irc.v0ts is None


def test_irc_requires_a_free_direction():
    atoms = Atoms('H', constraint=FixAtoms([0]),
                  calculator=_Quadratic([2., 3., -0.5]))
    irc = IRC(atoms, logfile=None)
    with pytest.raises(RuntimeError, match="No free coordinates"):
        irc.run(steps=1)
    assert irc.v0ts is None


def test_irc_respects_initial_eigensolver_limit():
    atoms = Atoms('H', calculator=_Quadratic([2., 3., -0.5]))
    irc = IRC(atoms, peskwargs={'gamma': 0.4, 'maxiter': 1},
              v0=np.array([1., 1., 0.]), logfile=None)
    with pytest.raises(RuntimeError, match="negative"):
        irc.run(steps=1)
    assert irc.pes.neval == 2  # Reference plus one probe.


def test_irc_takes_first_step_from_converged_ts():
    """IRC must apply the initial displacement even when the input TS already
    has |F| < fmax.

    Regression for the ASE >= 3.28 optimizer loop, which checks
    ``gradient_converged()`` rather than ``converged()``. IRC only overrode
    ``converged()`` (where the ``first``-step guard lives), so an IRC started
    from a converged TS "converged" at 0 steps and returned the TS unchanged.
    """
    x0 = _ts().get_positions()
    ends = {}
    for direction in ('forward', 'reverse'):
        atoms = _ts()
        irc = IRC(atoms, dx=0.1, keep_going=True, logfile=None)
        converged = irc.run(fmax=0.05, steps=100, direction=direction)
        assert converged
        assert irc.converged()
        assert irc.nsteps > 0, f"{direction} IRC took no steps"
        assert np.abs(atoms.get_positions() - x0).max() > 1e-3, \
            f"{direction} IRC did not leave the TS"
        ends[direction] = atoms.get_positions()

    # forward and reverse must descend to opposite sides of the TS
    assert np.abs(ends['forward'] - ends['reverse']).max() > 1e-2


@pytest.mark.parametrize('constraint_source', ['ase', 'sella'])
def test_irc_inner_loop_ignores_forces_on_fixed_atoms(constraint_source):
    atoms = Atoms('HH', positions=np.zeros((2, 3)))
    atoms.calc = _SaddleWithFrozenForce()
    kwargs = {}
    if constraint_source == 'ase':
        atoms.set_constraint(FixAtoms([0]))
    else:
        constraints = Constraints(atoms)
        constraints.fix_translation(0)
        kwargs['constraints'] = constraints

    irc = IRC(
        atoms, dx=0.1, ninner_iter=3, eta=1e-4, logfile=None, **kwargs
    )
    irc.run(direction='forward', fmax=1e-4, fmax_inner=1e-4, steps=1)

    assert irc.nsteps == 1


def test_irc_log_uses_projected_forces(tmp_path):
    atoms = Atoms('HH', positions=np.zeros((2, 3)))
    atoms.calc = _SaddleWithFrozenForce()
    constraints = Constraints(atoms)
    constraints.fix_translation(0)
    logfile = tmp_path / 'irc.log'

    irc = IRC(atoms, constraints=constraints, logfile=str(logfile))
    irc.run(fmax=1e-4, steps=0)
    irc.close()

    row = next(
        line for line in logfile.read_text().splitlines()
        if line.startswith('IRC:')
    )
    assert float(row.split()[-1]) == pytest.approx(0.0)
