"""
Partners of a degenerate irrep must transform into each other by that irrep's matrices:
O_g [p_0 ... p_{d-1}] = [p_0 ... p_{d-1}] D(g) for every operation g. Spanning the right
subspace is not enough, since code that builds one partner's data from another's (e.g. a
finite-difference code exploiting degeneracy) relies on D(g) itself.
"""
import numpy as np
import pytest
import molsym
from pathlib import Path
from molsym.salcs.polynomial_functions import PolynomialFunctions

TEST_DIR = Path(__file__).resolve().parent

# 3 B-O bonds, 3 O-B-O angles, 3 O-H bonds of the C3h test molecule
C3H_ICS = ([[0, 1], "R1"], [[0, 2], "R2"], [[0, 3], "R3"],
           [[1, 0, 2], "A1"], [[2, 0, 3], "A2"], [[3, 0, 1], "A3"],
           [[1, 4], "RH1"], [[2, 5], "RH2"], [[3, 6], "RH3"])


def symmetrized_symtext(name, nonstandard=False):
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / f"{name}.xyz"))
    symtext = molsym.Symtext.from_molecule(mol)
    return molsym.Symtext.nonstandard_symtext(symtext) if nonstandard else symtext


def cartesian_operations(symtext):
    """Each operation as a matrix on the Cartesian displacements, from the atom map and symel.rrep."""
    n = symtext.mol.natoms
    out = []
    for g, symel in enumerate(symtext.symels):
        T = np.zeros((3 * n, 3 * n))
        for a in range(n):
            b = symtext.atom_map[a, g]
            T[3 * b:3 * b + 3, 3 * a:3 * a + 3] = symel.rrep
        out.append(T)
    return out


def function_set_operations(symtext, fxn_set):
    """Each operation as a matrix on the function set's basis, as the set itself defines it:
    its special_function applied with a one-dimensional identity irrep."""
    n = len(fxn_set)
    identity_irrep = np.ones((len(symtext), 1, 1))
    out = []
    for g in range(len(symtext)):
        T = np.zeros((n, n))
        for c in range(n):
            T[:, c] = np.real(fxn_set.special_function(np.zeros((1, 1, n)), c, g, identity_irrep)[0, 0])
        out.append(T)
    return out


def assert_partners_transform(symtext, salcs, operations):
    """Checks every complete partner set of every degenerate irrep; returns how many were checked."""
    checked = {"real": 0, "complex_pair": 0}
    for h, irrep in enumerate(symtext.irreps):
        if irrep.d < 2:
            continue
        sets = {}
        for k in salcs.salcs_by_irrep[h]:
            s = salcs[k]
            sets.setdefault((s.bfxn, s.j), {})[s.i] = s.coeffs
        for partners in sets.values():
            if irrep.complex_pair:
                # Both partners come from the same projector column, so they always come together
                assert sorted(partners) == [0, 1]
            elif len(partners) != irrep.d:
                continue  # a partner dropped as linearly dependent on SALCs already found
            P = np.column_stack([partners[i] for i in range(irrep.d)])
            for g, T in enumerate(operations):
                np.testing.assert_allclose(T @ P, P @ symtext.irrep_mats[irrep.symbol][g], atol=1e-8)
            checked["complex_pair" if irrep.complex_pair else "real"] += 1
    return checked


@pytest.mark.parametrize("nonstandard", [False, True])
@pytest.mark.parametrize("name", ["C3", "C3h", "S4", "C3v", "D3h", "Td"])
def test_cartesian_partners_transform_by_irrep_matrices(name, nonstandard):
    symtext = symmetrized_symtext(name, nonstandard)
    salcs = molsym.salcs.ProjectionOp(symtext, molsym.salcs.CartesianCoordinates(symtext))
    checked = assert_partners_transform(symtext, salcs, cartesian_operations(symtext))
    assert sum(checked.values()) > 0
    assert (checked["complex_pair"] > 0) == any(irrep.complex_pair for irrep in symtext.irreps)


@pytest.mark.parametrize("fxn_set_name, name", [
    ("internal coordinates", "C3h"),
    ("spherical harmonics", "C3h"),
    # The monomial basis is not orthonormal under a C3, so partners from one projector
    # column differ in length; they must still be scaled alike
    ("polynomials", "C3h"),
    ("polynomials", "C3"),
    ("polynomials", "S4"),
])
def test_other_function_set_partners_transform_by_irrep_matrices(fxn_set_name, name):
    symtext = symmetrized_symtext(name)
    if fxn_set_name == "internal coordinates":
        fxn_set = molsym.salcs.InternalCoordinates(symtext, C3H_ICS)
    elif fxn_set_name == "spherical harmonics":
        fxn_set = molsym.salcs.SphericalHarmonics(symtext, [[0, 0, 1]] * 4 + [[0]] * 3)
    else:
        fxn_set = PolynomialFunctions(symtext, degree=2)
    salcs = molsym.salcs.ProjectionOp(symtext, fxn_set, project_Eckart=None)
    checked = assert_partners_transform(symtext, salcs, function_set_operations(symtext, fxn_set))
    assert checked["complex_pair"] > 0


@pytest.mark.parametrize("name", ["C3", "C3h", "S4", "Th", "C3v", "D3h", "Td", "D6h"])
def test_dipole_components_transform_as_assigned_partners(name):
    """assign_dipole_irrep says which of x, y, z is which partner of which irrep; those
    components must transform by the irrep's matrices in exactly that order."""
    symtext = symmetrized_symtext(name)
    assigned = 0
    for irrep in symtext.irreps:
        components = symtext.assign_dipole_irrep[irrep.symbol]
        if not components:
            continue
        assert len(components) == irrep.d
        Q = np.zeros((3, irrep.d))
        for xyz, partner in components:
            Q[xyz, partner] = 1.0
        for g, symel in enumerate(symtext.symels):
            np.testing.assert_allclose(np.asarray(symel.rrep) @ Q, Q @ symtext.irrep_mats[irrep.symbol][g], atol=1e-8)
        assigned += len(components)
    # In the standard frame every component is assigned, to the irreps the characters say are dipole active
    assert assigned == 3
    assert {s for s, c in symtext.assign_dipole_irrep.items() if c} == symtext.dipole_active_irreps()
