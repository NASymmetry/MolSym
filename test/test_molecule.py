import pytest
import os
import numpy as np
from copy import deepcopy
import molsym


mass_tol = 1e-8
coord_tol = 1e-6

PATH = os.path.dirname(os.path.realpath(__file__))
h2o_file = os.path.join(PATH, "xyz", "water.xyz")

atoms = ["O", "H", "H"]
coords = np.array([
    [1.2091536548, 1.7664118189,-0.0171613972],
    [2.1984800075, 1.7977100627, 0.0121161719],
    [0.9197881882, 2.4580185570, 0.6297938832]])
masses = [15.99491461957, 1.00782503223, 1.00782503223]
molsym_mol = molsym.Molecule(atoms, coords, masses)
com = np.array([1.24832167, 1.80686373, 0.02067886])

schema = {"symbols": atoms,
          "geometry": coords
          }

psi_schema = {"elem": atoms,
              "geom": coords
          }

def mols_are_same(mol1, mol2):
    for i in range(len(mol1)):
        assert mol1.atoms[i] == mol2.atoms[i]
        assert np.isclose(mol1.masses[i], mol2.masses[i], atol=mass_tol)
    assert np.isclose(mol1.coords, mol2.coords, atol=coord_tol).all()

def test_mol_from_schema():
    newmol = molsym.Molecule.from_schema(schema)
    mols_are_same(molsym_mol, newmol)

def test_mol_from_file():
    newmol = molsym.Molecule.from_file(h2o_file, keep_angstrom=True)
    mols_are_same(molsym_mol, newmol)

def test_mol_from_psi4_schema():
    newmol = molsym.Molecule.from_psi4_schema(psi_schema)
    mols_are_same(molsym_mol, newmol)

def test_find_com():
    assert np.isclose(molsym_mol.find_com(), com, atol=coord_tol).all

def test_is_at_com():
    newmol = deepcopy(molsym_mol)
    newmol.coords -= np.repeat(com, 3).reshape((3,3)).T
    assert newmol.is_at_com()

def test_eq():
    assert molsym.Molecule.from_file(h2o_file, keep_angstrom=True) == molsym_mol
    assert molsym.Molecule.from_schema(schema) == molsym_mol
    assert molsym.Molecule.from_psi4_schema(psi_schema) == molsym_mol


@pytest.mark.parametrize("n_deuterium, point_group", [(0, "Td"), (1, "C3v"), (2, "C2v"), (3, "C3v"), (4, "Td")])
def test_isotopologue_point_groups(n_deuterium, point_group):
    """Atoms are symmetry equivalent only if they have the same mass, so a D among Hs is not."""
    methane = molsym.Molecule.from_file(os.path.join(PATH, "xyz", "methane.xyz"))
    masses = list(methane.masses[:5 - n_deuterium]) + [2.01410177812] * n_deuterium
    mol = molsym.Molecule(list(methane.atoms), methane.coords.copy(), masses)
    symtext = molsym.Symtext.from_molecule(mol)
    assert symtext.pg.str == point_group
    assert sorted(len(sea.subset) for sea in mol.find_SEAs()) == sorted([1, 4 - n_deuterium, n_deuterium] if 0 < n_deuterium < 4 else [1, 4])
