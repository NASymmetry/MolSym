import numpy as np
import pytest
import molsym
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent

# Point groups with complex-conjugate pairs of irreps, e.g. E(1)/E(2)
COMPLEX_GROUPS = ["C3", "C3h", "S4", "Th"]


def cartesian_salcs(name, nonstandard):
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / f"{name}.xyz"))
    symtext = molsym.Symtext.from_molecule(mol)
    if nonstandard:
        symtext = molsym.Symtext.nonstandard_symtext(symtext)
    salcs = molsym.salcs.ProjectionOp(symtext, molsym.salcs.CartesianCoordinates(symtext))
    salcs.sort_to("blocks")
    return symtext, salcs


def cartesian_operations(symtext):
    """Each symmetry operation as a matrix acting on Cartesian displacements of all atoms."""
    n = symtext.mol.natoms
    out = []
    for g, symel in enumerate(symtext.symels):
        T = np.zeros((3 * n, 3 * n))
        for a in range(n):
            b = symtext.atom_map[a, g]
            T[3 * b:3 * b + 3, 3 * a:3 * a + 3] = symel.rrep
        out.append(T)
    return out


def pairwise_hessian(mol):
    """Hessian of springs between all atom pairs, stiffness set by the pair of elements and the distance.
    It has the full point-group symmetry of the molecule and no more."""
    X = np.asarray(mol.coords, dtype=float)
    n = len(X)
    H = np.zeros((3 * n, 3 * n))
    stiffness = {}
    for i in range(n):
        for j in range(i + 1, n):
            d = X[i] - X[j]
            r = np.linalg.norm(d)
            pair = tuple(sorted((str(mol.atoms[i]), str(mol.atoms[j]))))
            stiffness.setdefault(pair, 0.3 + 0.17 * len(stiffness))
            blk = stiffness[pair] * np.exp(-0.4 * r) * np.outer(d, d) / r**2
            H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += blk
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += blk
            H[3 * i:3 * i + 3, 3 * j:3 * j + 3] -= blk
            H[3 * j:3 * j + 3, 3 * i:3 * i + 3] -= blk
    return H


@pytest.mark.parametrize("nonstandard", [False, True])
@pytest.mark.parametrize("name", COMPLEX_GROUPS)
def test_complex_pairs_are_joined_into_real_irreps(name, nonstandard):
    symtext, salcs = cartesian_salcs(name, nonstandard)
    # The Symtext's irreps are real, and the SALCs are labeled by exactly those irreps
    assert not symtext.complex
    assert salcs.irreps is symtext.irreps
    pairs = [ir for ir in symtext.irreps if ir.complex_pair]
    assert pairs and all(ir.d == 2 for ir in pairs)
    assert not any("(1)" in ir.symbol or "(2)" in ir.symbol for ir in symtext.irreps)
    for irrep in symtext.irreps:
        assert not np.iscomplexobj(symtext.irrep_mats[irrep.symbol])
    assert len(salcs.salcs_by_irrep) == len(symtext.irreps)
    for irrep, idx in zip(symtext.irreps, salcs.salcs_by_irrep):
        assert all(salcs[k].irrep.symbol == irrep.symbol for k in idx)
        if irrep.complex_pair:
            # sorted by blocks: partner 0 (real parts) of every copy, then partner 1 (imaginary parts)
            half = len(idx) // 2
            assert [salcs[k].i for k in idx] == [0] * half + [1] * half


@pytest.mark.parametrize("nonstandard", [False, True])
@pytest.mark.parametrize("name", COMPLEX_GROUPS + ["C3v", "D3h", "Td"])
def test_salcs_of_each_irrep_span_an_invariant_subspace(name, nonstandard):
    """Every symmetry operation maps the SALCs of an irrep into their own span. Before the
    complex pairs were joined, the real parts filed under E(1) were rotated into the imaginary
    parts filed under E(2)."""
    symtext, salcs = cartesian_salcs(name, nonstandard)
    B = salcs.basis_transformation_matrix
    np.testing.assert_allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-8)
    operations = cartesian_operations(symtext)
    for idx in salcs.salcs_by_irrep:
        if not idx:
            continue
        Bh = B[:, idx]
        for T in operations:
            np.testing.assert_allclose(Bh @ (Bh.T @ (T @ Bh)), T @ Bh, atol=1e-8)


@pytest.mark.parametrize("name", COMPLEX_GROUPS)
def test_symmetric_hessian_is_block_diagonal_over_real_irreps(name):
    symtext, salcs = cartesian_salcs(name, nonstandard=True)
    B = salcs.basis_transformation_matrix
    Hq = B.T @ pairwise_hessian(symtext.mol) @ B
    blocks = salcs.salcs_by_irrep
    for h1, idx1 in enumerate(blocks):
        for h2, idx2 in enumerate(blocks):
            if h1 != h2 and idx1 and idx2:
                np.testing.assert_allclose(Hq[np.ix_(idx1, idx2)], 0, atol=1e-8)
    # A joined pair's block is [[A, K], [-K, A]] with K antisymmetric: not I (x) A, so K,
    # which splitting the pair into E(1) and E(2) blocks would drop, has to be kept.
    largest_K = 0.0
    for irrep, idx in zip(salcs.irreps, blocks):
        if irrep.complex_pair and idx:
            m = len(idx) // 2
            blk = Hq[np.ix_(idx, idx)]
            A, K = blk[:m, :m], blk[:m, m:]
            np.testing.assert_allclose(blk[m:, m:], A, atol=1e-8)
            np.testing.assert_allclose(blk[m:, :m], -K, atol=1e-8)
            np.testing.assert_allclose(K, -K.T, atol=1e-8)
            largest_K = max(largest_K, np.abs(K).max())
    assert largest_K > 1e-2


def c3h_symtext(complex_irreps):
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / "C3h.xyz"))
    return molsym.Symtext.from_molecule(mol, complex_irreps=complex_irreps)


def cartesian_characters(symtext):
    """Characters of the 3N Cartesian displacements, one per symmetry operation."""
    return np.array([sum(np.trace(symel.rrep) for a in range(symtext.mol.natoms) if symtext.atom_map[a, g] == a)
                     for g, symel in enumerate(symtext.symels)])


def test_c3h_irreps_real_by_default_complex_on_request():
    real = c3h_symtext(complex_irreps=False)
    assert [(ir.symbol, ir.d, ir.complex_pair) for ir in real.irreps] == [
        ("A'", 1, False), ("E'", 2, True), ("A''", 1, False), ("E''", 2, True)]
    assert not real.complex and real.character_table.dtype == np.float64
    cplx = c3h_symtext(complex_irreps=True)
    assert [(ir.symbol, ir.d) for ir in cplx.irreps] == [
        ("A'", 1), ("E(1)'", 1), ("E(2)'", 1), ("A''", 1), ("E(1)''", 1), ("E(2)''", 1)]
    assert cplx.complex and np.iscomplexobj(cplx.character_table)
    # The joined irrep's character is the sum of the pair's
    np.testing.assert_allclose(real.character_table[1], (cplx.character_table[1] + cplx.character_table[2]).real, atol=1e-12)


@pytest.mark.parametrize("complex_irreps", [False, True])
def test_reduction_matches_salc_counts(complex_irreps):
    """A joined irrep's character has norm 2, which the reduction must divide out."""
    symtext = c3h_symtext(complex_irreps)
    counts = symtext.reduction_coefficients(cartesian_characters(symtext), by_class=False)
    salcs = molsym.salcs.ProjectionOp(symtext, molsym.salcs.CartesianCoordinates(symtext), project_Eckart=None)
    assert [len(idx) for idx in salcs.salcs_by_irrep] == [n * ir.d for n, ir in zip(counts, symtext.irreps)]
    assert sum(n * ir.d for n, ir in zip(counts, symtext.irreps)) == 3 * symtext.mol.natoms


