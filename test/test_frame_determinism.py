import copy
import warnings
import numpy as np
import pytest
import molsym
from pathlib import Path
from molsym.symtext.point_group import PointGroup
from molsym.symtext.symtext_helper import canonical_axis_sign, canonical_frame_axes

TEST_DIR = Path(__file__).resolve().parent


def nonstandard_salcs(mol):
    symtext = molsym.Symtext.nonstandard_symtext(molsym.Symtext.from_molecule(mol))
    salcs = molsym.salcs.ProjectionOp(symtext, molsym.salcs.CartesianCoordinates(symtext))
    salcs.sort_to("blocks")
    return symtext, salcs


@pytest.mark.parametrize("fn", ["sxyz/S4", "sxyz/C3h", "sxyz/D3h", "xyz/ammonia", "xyz/ammonia_rotated", "xyz/benzene", "xyz/water"])
def test_round_off_does_not_change_salcs(fn):
    """Geometries that differ by a few ULPs, as a molecule round-tripped through a schema can,
    must give the same frame and the same SALCs; the axis signs used to follow the round-off."""
    mol0 = molsym.Molecule.from_file(TEST_DIR / f"{fn}.xyz")
    rng = np.random.default_rng(1)
    ref = None
    for trial in range(8):
        mol = copy.deepcopy(mol0)
        if trial:
            ulps = rng.integers(-3, 4, size=mol.coords.shape)
            mol.coords = mol.coords + ulps * np.spacing(np.abs(mol.coords) + 1.0)
        symtext, salcs = nonstandard_salcs(mol)
        B = salcs.basis_transformation_matrix
        if ref is None:
            ref = (symtext.rotate_to_std, B)
        else:
            np.testing.assert_allclose(symtext.rotate_to_std, ref[0], atol=1e-10)
            np.testing.assert_allclose(B, ref[1], atol=1e-10)


# Ih (icosahedron.xyz) is left out because it is slow; test_icosahedral_saxis_keeps_its_sign covers it
FRAME_TEST_MOLECULES = ["C1", "Ci", "Cs", "C2", "C3", "S4", "C2v", "C3v", "C2h", "C3h", "D2", "D3", "D2d", "D4d",
                        "D3h", "D4h", "D5h", "D6h", "Td", "Th", "ethylene", "Cinfv", "Dinfh"]
_reference_frames = {}


@pytest.mark.parametrize("flip", [(-1, 1), (1, -1), (-1, -1)])
@pytest.mark.parametrize("name", FRAME_TEST_MOLECULES)
def test_frame_does_not_depend_on_axis_signs(name, flip, monkeypatch):
    """The axes find_point_group returns may come with either sign; the standard frame must not."""
    import molsym.symtext.symtext as symtext_module
    mol = molsym.Molecule.from_file(TEST_DIR / "sxyz" / f"{name}.xyz")
    if name not in _reference_frames:
        _reference_frames[name] = molsym.Symtext.from_molecule(copy.deepcopy(mol))
    ref = _reference_frames[name]
    find_point_group = symtext_module.find_point_group

    def find_point_group_flipped(m):
        pg, (paxis, saxis) = find_point_group(m)
        return pg, (flip[0] * np.asarray(paxis, dtype=float), flip[1] * np.asarray(saxis, dtype=float))

    monkeypatch.setattr(symtext_module, "find_point_group", find_point_group_flipped)
    symtext = molsym.Symtext.from_molecule(copy.deepcopy(mol))
    assert symtext.pg.str == ref.pg.str
    np.testing.assert_allclose(symtext.rotate_to_std, ref.rotate_to_std, atol=1e-12)


def test_canonical_axis_sign():
    tol = 1e-5
    np.testing.assert_array_equal(canonical_axis_sign([0.0, 0.0, -1.0], tol), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(canonical_axis_sign([1e-17, -0.6, 0.8], tol), [-1e-17, 0.6, -0.8])
    np.testing.assert_array_equal(canonical_axis_sign([-1e-17, -0.6, 0.8], tol), [1e-17, 0.6, -0.8])
    np.testing.assert_array_equal(canonical_axis_sign([0.0, 0.0, 0.0], tol), [0.0, 0.0, 0.0])


def test_icosahedral_saxis_keeps_its_sign():
    """A half-turn about the C5 axis z is not in I or Ih, so only paxis may be flipped."""
    paxis, saxis = canonical_frame_axes(PointGroup.from_string("Ih"), [0, 0, -1.0], [-1.0, 0, 0], 1e-5)
    np.testing.assert_array_equal(paxis, [0, 0, 1.0])
    np.testing.assert_array_equal(saxis, [-1.0, 0, 0])
    paxis, saxis = canonical_frame_axes(PointGroup.from_string("D3h"), [0, 0, -1.0], [-1.0, 0, 0], 1e-5)
    np.testing.assert_array_equal(saxis, [1.0, 0, 0])


def test_nonstandard_symtext_does_not_warn():
    """The spherical-harmonic SALCs used to find nonstandard irrep matrices are QR'd, so they
    need not be orthogonal, and that is no reason to warn the user."""
    mol = molsym.symmetrize(molsym.Molecule.from_file(TEST_DIR / "sxyz" / "octahedron.xyz"))
    symtext = molsym.Symtext.from_molecule(mol)
    assert symtext.pg.str == "Oh"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        molsym.Symtext.nonstandard_symtext(symtext)


@pytest.mark.parametrize("name", ["Td", "Th"])
def test_input_frame_of_slightly_asymmetric_cubic_molecule(name):
    """Axes found separately from a geometry with 1e-6 noise are not exactly perpendicular. The
    frame built from them must still be a rotation, or the input-frame irrep matrices cannot be
    solved for (as happens to a molecule typed with about six decimals)."""
    mol = molsym.Molecule.from_file(TEST_DIR / "sxyz" / f"{name}.xyz")
    mol.coords = mol.coords + np.random.default_rng(0).normal(scale=1e-6, size=mol.coords.shape)
    symtext = molsym.Symtext.from_molecule(mol)
    assert symtext.pg.str == name
    Q = symtext.reverse_rotate
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    molsym.Symtext.nonstandard_symtext(symtext)
