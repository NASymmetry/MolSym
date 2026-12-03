"""
    Put old bugged cases here so we can make sure we don't reintroduce them!
"""
import os
import numpy as np
import molsym

PATH = os.path.dirname(os.path.realpath(__file__))
# Test formaldehyde. Bug was planar molecules not being assigned a secondary axis
def test_formaldehyde():
    file_path = os.path.join(PATH, "xyz", f"formaldehyde.xyz")
    mol = molsym.Molecule.from_file(file_path)
    pg, (paxis, saxis) = molsym.find_point_group(mol)

    assert pg == "C2v"
    x,y,z = np.eye(3)
    assert (np.isclose(paxis, z).all() or np.isclose(paxis, -z).all())
    assert (np.isclose(saxis, x).all() or np.isclose(saxis, -x).all())

# Test the principal axis of a linear molecule
def test_nitrogen_rotated():
    file_path = os.path.join(PATH, "xyz", f"nitrogen_rotated.xyz")
    mol = molsym.Molecule.from_file(file_path)
    pg, (paxis, saxis) = molsym.find_point_group(mol)

    assert pg == "D0h"
    bond = np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])
    assert (np.isclose(paxis, bond).all() or np.isclose(paxis, -bond).all())

# Hydrogen peroxide. Bug: a geometry planar to within tol, but whose plane fails the sigma_h test
# by a hair (reflection moves each atom twice its out-of-plane distance), had its plane taken as a
# sigma_v although it is perpendicular to the C2 axis, giving an impossible C2v that then failed
# atom mapping. Geometry: CFOUR's trans transition state, 3e-6 bohr out of plane (psi4 test_vibanalysis).
_HOOH_MASSES = [1.007825035, 15.994914630, 15.994914630, 1.007825035]

def test_hooh_near_planar_ts():
    coords = np.array([[ 1.83199008, -1.57622903, -0.00000556],
                       [ 1.31720978,  0.13813086,  0.00000035],
                       [-1.31720978, -0.13813086,  0.00000035],
                       [-1.83199008,  1.57622903, -0.00000556]])
    mol = molsym.Molecule(["H", "O", "O", "H"], coords, _HOOH_MASSES)
    pg, _ = molsym.find_point_group(mol)
    assert pg == "C2"
    assert molsym.Symtext.from_molecule(molsym.Molecule(["H", "O", "O", "H"], coords, _HOOH_MASSES)).pg.str == "C2"

def test_hooh_dihedrals():
    # equilibrium (skewed) HOOH is C2; the planar trans and cis transition states are C2h and C2v
    for dihedral, expected in [(112.0, "C2"), (180.0, "C2h"), (0.0, "C2v")]:
        t = np.radians(dihedral)
        coords = np.array([[-0.75, 1.75, 0.0], [-0.70, 0.0, 0.0], [0.70, 0.0, 0.0],
                           [0.75, 1.75 * np.cos(t), 1.75 * np.sin(t)]])
        mol = molsym.Molecule(["H", "O", "O", "H"], coords, _HOOH_MASSES)
        assert molsym.find_point_group(mol)[0] == expected
        assert molsym.Symtext.from_molecule(molsym.Molecule(["H", "O", "O", "H"], coords, _HOOH_MASSES)).pg.str == expected
