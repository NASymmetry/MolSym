import copy
import numpy as np
import pytest
import molsym
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent


def reflection(normal):
    n = np.asarray(normal, dtype=float)
    return np.eye(3) - 2 * np.outer(n, n) / n.dot(n)


def half_turn(axis):
    a = np.asarray(axis, dtype=float)
    return 2 * np.outer(a, a) / a.dot(a) - np.eye(3)


def salc_counts(symtext, project_Eckart="both"):
    if not symtext.is_nonstandard:
        symtext = molsym.Symtext.nonstandard_symtext(symtext)
    salcs = molsym.salcs.ProjectionOp(symtext, molsym.salcs.CartesianCoordinates(symtext), project_Eckart=project_Eckart)
    return {ir.symbol: len(idx) for ir, idx in zip(salcs.irreps, salcs.salcs_by_irrep)}


def original_frame_operations(symtext):
    """The subgroup's operations in the frame of the molecule the parent was built from."""
    Q = symtext.reverse_rotate
    return [Q @ np.asarray(s.rrep, dtype=float) @ Q.T for s in symtext.symels]


# Single atom (Kh)

@pytest.mark.parametrize("subgroup", ["C1", "c1", "Ci", "Cs", "C2", "C2v", "C2h", "D2", "D2h", "Oh"])
def test_subgroups_of_an_atom(subgroup):
    atom = molsym.Molecule(["Ne"], np.array([[0.3, -0.2, 0.1]]), [19.99244018])
    symtext = molsym.Symtext.from_molecule(atom)
    assert symtext.pg.str == "Kh"
    sub = symtext.subgroup_symtext(subgroup)
    assert sub.pg.str.lower() == subgroup.lower()
    # An atom's displacements are its three translations
    assert sum(salc_counts(sub).values()) == 0
    assert sum(salc_counts(sub, project_Eckart=None).values()) == 3


def test_linear_subgroups_of_an_atom_are_refused():
    atom = molsym.Molecule(["Ne"], np.zeros((1, 3)), [19.99244018])
    with pytest.raises(ValueError):
        molsym.Symtext.from_molecule(atom).subgroup_symtext("C0v")


# Choosing among subgroups with the same name

@pytest.fixture
def water():
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "xyz" / "water.xyz"))
    X = mol.coords - mol.find_com()
    plane_normal = np.cross(X[1] - X[0], X[2] - X[0])
    c2_axis = (X[1] + X[2]) / 2 - X[0]
    return mol, plane_normal, c2_axis, np.cross(plane_normal, c2_axis)


@pytest.mark.parametrize("nonstandard_parent", [False, True])
def test_cs_subgroup_of_water_by_its_plane(water, nonstandard_parent):
    mol, plane_normal, c2_axis, bisector_normal = water
    parent = molsym.Symtext.from_molecule(copy.deepcopy(mol))
    if nonstandard_parent:
        parent = molsym.Symtext.nonstandard_symtext(parent)
    # Molecular plane (the one Psi4 takes): every vibration is symmetric under it
    in_plane = parent.subgroup_symtext("cs", operations=[reflection(plane_normal)])
    assert salc_counts(in_plane) == {"A'": 3, "A''": 0}
    assert any(np.allclose(R, reflection(plane_normal), atol=1e-8) for R in original_frame_operations(in_plane))
    # Bisecting plane: the antisymmetric stretch is A''
    bisecting = parent.subgroup_symtext("cs", operations=[np.eye(3), reflection(bisector_normal)])
    assert salc_counts(bisecting) == {"A'": 2, "A''": 1}
    assert any(np.allclose(R, reflection(bisector_normal), atol=1e-8) for R in original_frame_operations(bisecting))
    # The whole group, given by its operations
    c2v = parent.subgroup_symtext("C2v", operations=[half_turn(c2_axis), reflection(plane_normal), reflection(bisector_normal)])
    assert c2v.pg.str == "C2v"


def test_wrong_operations_are_refused(water):
    mol, plane_normal, c2_axis, bisector_normal = water
    parent = molsym.Symtext.from_molecule(copy.deepcopy(mol))
    with pytest.raises(ValueError):  # a C2 is not a Cs group
        parent.subgroup_symtext("Cs", operations=[half_turn(c2_axis)])
    with pytest.raises(Exception, match="not mapped"):  # not a symmetry of water
        parent.subgroup_symtext("Cs", operations=[reflection(c2_axis)])


@pytest.mark.parametrize("c2_axis", [0, 1, 2])
def test_c2v_subgroups_of_d2h(c2_axis):
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / "ethylene.xyz"))
    parent = molsym.Symtext.from_molecule(copy.deepcopy(mol))
    assert parent.pg.str == "D2h"
    # D2h's operations in the original frame are diagonal there, along its three C2 axes
    axes = parent.reverse_rotate.T
    ops = [half_turn(axes[c2_axis])] + [reflection(axes[k]) for k in range(3) if k != c2_axis]
    sub = parent.subgroup_symtext("C2v", operations=ops)
    built = original_frame_operations(sub)
    assert all(any(np.allclose(R, S, atol=1e-8) for S in built) for R in ops)


def test_c2v_subgroups_of_co2_by_their_operations():
    """A linear parent has no explicit symmetry elements; the operations alone place the subgroup.
    CO2 has C2v subgroups with the C2 along the molecular axis and across it."""
    axis = np.array([0.3, 0.4, 2.2]) / np.linalg.norm([0.3, 0.4, 2.2])
    co2 = molsym.Molecule(["O", "C", "O"], np.array([1.1 * axis, np.zeros(3), -1.1 * axis]),
                          [15.99491461957, 12.0, 15.99491461957])
    parent = molsym.Symtext.from_molecule(copy.deepcopy(co2))
    assert parent.pg.str == "D0h"
    across = np.cross(axis, [1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)
    third = np.cross(axis, across)
    for ops in ([half_turn(axis), reflection(across), reflection(third)],     # C2 along the axis
                [half_turn(across), reflection(axis), reflection(third)]):    # C2 across it
        sub = parent.subgroup_symtext("C2v", operations=ops)
        built = original_frame_operations(sub)
        assert all(any(np.allclose(R, S, atol=1e-8) for S in built) for R in ops)
        assert sum(salc_counts(sub).values()) == 4  # 3N - 5 vibrations


@pytest.mark.parametrize("complex_irreps", [False, True])
def test_subgroup_keeps_the_choice_of_complex_irreps(complex_irreps):
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / "D3h.xyz"))
    parent = molsym.Symtext.from_molecule(mol, complex_irreps=complex_irreps)
    assert not parent.complex  # D3h itself has no complex irreps
    sub = parent.subgroup_symtext("C3h")
    assert sub.complex == complex_irreps
    expected = ["A'", "E(1)'", "E(2)'", "A''", "E(1)''", "E(2)''"] if complex_irreps else ["A'", "E'", "A''", "E''"]
    assert [irrep.symbol for irrep in sub.irreps] == expected
