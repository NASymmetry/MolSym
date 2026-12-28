import numpy as np
import re
from molsym.molecule import Molecule
from molsym import find_point_group
from .point_group import PointGroup
from .general_irrep_mats import pg_to_symels, join_complex_pairs
from .symtext_helper import get_atom_mapping, rotate_mol_to_symels, get_linear_atom_mapping, get_class_name, canonical_frame_axes, symel_from_matrix, same_operations
from .multiplication_table import build_mult_table, subgroup_by_name, subgroup_axes, multiply, inverse
class Symtext():
    """
    Fundamental object of MolSym, holds most of the symmetry information of the molecule.

    Some point groups (C3, C3h, S4, T, Th, ...) have pairs of complex-conjugate irreps, such
    as E(1)' and E(2)' of C3h. By default each pair is joined into one real 2D irrep (E'),
    so the irreps, their matrices, the character table and every SALC are real. With
    complex_irreps=True the pairs are kept, and SALCs of them are complex.
    """
    def __init__(self, mol, rotate_to_std, reverse_rotate, pg, symels, atom_map, mult_table, irreps, irrep_mats, complex_irreps=False) -> None:
        self.mol = mol
        self.rotate_to_std = rotate_to_std
        self.reverse_rotate = reverse_rotate
        self.pg = pg
        self.complex_irreps = complex_irreps
        if not complex_irreps and irreps:
            irreps, irrep_mats = join_complex_pairs(irreps, irrep_mats)
        # True when some irreps are complex, which needs complex_irreps and a group that has them
        self.complex = any(irrep.sub_idx is not None for irrep in irreps)
        self.symels = symels
        self.atom_map = atom_map
        self.mult_table = mult_table
        if pg.is_linear:
            # Haar measure
            if pg.family == "C":
                self.order = 4*np.pi
            elif pg.family == "D":
                self.order = 8*np.pi
        else:
            self.order = len(symels)
        self.irreps = irreps
        self.irrep_mats = irrep_mats
        if self.pg.is_linear:
            self.character_table = None
        else:
            self.get_character_table()
        self.assign_dipole_irrep = self.dipole_components_to_irrep()
        self.is_nonstandard = False

    def __len__(self):
        return len(self.symels)

    def __repr__(self):
        if self.pg.is_linear:
            return f"\n{self.mol}\nAtom map:\n{self.atom_map}"
        return f"\n{self.mol}\n{self.character_table}\n{self.symels}\nAtom map:\n{self.atom_map}\nMultiplication Table\n{self.mult_table}"

    @classmethod
    def empty(cls):
        mol = None
        rotate_to_std = None
        reverse_rotate = None
        pg = PointGroup.from_string("C1")
        symels = []
        atom_map = []
        mult_table = []
        irreps = []
        irrep_mats = []
        return Symtext(mol, rotate_to_std, reverse_rotate, pg, symels, atom_map, mult_table, irreps, irrep_mats)


    @classmethod
    def nonstandard_symtext(cls, symtext, max_degree=10):
        """
        Return the original-orientation Symtext.

        For linear groups and Kh, whose symmetry elements carry no matrices,
        only the molecule is moved back to its original frame.

        :type symtext: molsym.Symtext
        :param max_degree: maximum angular momentum l to search before giving up
        :type max_degree: int
        :rtype: molsym.Symtext
        """
        # deferred import: molsym.salcs already imports from molsym.symtext,
        # so importing it back here at module level would invert that
        # dependency direction.
        from molsym.salcs.nonstandard_frame import build_nonstandard_symtext
        return build_nonstandard_symtext(symtext, max_degree=max_degree)

    @classmethod
    def from_molecule(cls, mol, complex_irreps=False):
        """
        Class method for creating a Symtext from a molsym.Molecule

        :type mol: molsym.Molecule
        :param complex_irreps: Keep complex-conjugate pairs of irreps (E(1), E(2)) instead of
            joining each into a real 2D irrep (E).
        :type complex_irreps: bool
        :rtype: molsym.Symtext
        """
        mol.translate(mol.find_com())
        pg_str, (paxis, saxis) = find_point_group(mol)
        pg = PointGroup.from_string(pg_str)
        # Round-off must not flip the standard frame, or SALCs would change sign with it
        paxis, saxis = canonical_frame_axes(pg, paxis, saxis, mol.tol)
        # Return transformation matrix so properties can be rotated to original configuration
        mol, reverse_rotate, rotate_to_std = rotate_mol_to_symels(mol, paxis, saxis)
        symels, irreps, irrep_mats = pg_to_symels(pg.str)
        if pg.is_linear:
            atom_map = get_linear_atom_mapping(mol, pg)
            return Symtext(mol, rotate_to_std, reverse_rotate, pg, symels, atom_map, None, irreps, irrep_mats, complex_irreps)
        atom_map = get_atom_mapping(mol, symels)
        mult_table = build_mult_table(symels)
        return Symtext(mol, rotate_to_std, reverse_rotate, pg, symels, atom_map, mult_table, irreps, irrep_mats, complex_irreps)

    @classmethod
    def from_file(cls, fn, complex_irreps=False):
        """
        Class method for creating a Symtext from a *.xyz file.

        :type fn: str
        :param complex_irreps: As for from_molecule.
        :type complex_irreps: bool
        :rtype: molsym.Symtext
        """
        import qcelemental as qcel
        with open(fn, "r") as lfn:
            strang = lfn.read()
        schema = qcel.models.v2.Molecule.from_data(strang).model_dump()
        mol = Molecule.from_schema(schema)
        return cls.from_molecule(mol, complex_irreps)
    
    def get_character_table(self):
        """
        Get character table data. Characters are calculated from the irreducible representation matrices, classes are determined from the multiplication table.
        """
        # Sort classes
        self.classes = []
        self.symel_to_class_map = [0 for i in range(len(self))]
        self.class_orders = []
        done = []
        for sidx, symel in enumerate(self.symels):
            if sidx in done:
                continue
            else:
                cc = []
                for sidx2, symel2 in enumerate(self.symels):
                    cc.append(multiply(self.mult_table, sidx2, sidx, inverse(self.mult_table, sidx2)))
                reduced = list(set(cc))
                for r in reduced:
                    self.symel_to_class_map[r] = len(self.classes)
                reduced.reverse()
                self.classes.append(get_class_name([self.symels[i] for i in reduced]))
                self.class_orders.append(len(reduced))
                done += reduced

        if self.complex:
            self.character_table = np.zeros((len(self.irreps), len(self.classes)), dtype=np.complex128)
        else:
            self.character_table = np.zeros((len(self.irreps), len(self.classes)))
        for irrep_idx, irrep in enumerate(self.irreps):
            for class_idx, class_name in enumerate(self.classes):
                self.character_table[irrep_idx,class_idx] = np.trace(self.irrep_mats[irrep.symbol][self.symel_to_class_map.index(class_idx)])

    def direct_product(self, *args):
        """
        Return direct product of irrep indices (*args).

        :type *args: int
        :rtype: NumPy array of shape (n,)
        """
        out = self.character_table[args[0],:]
        for arg in args[1:]:
            out = np.multiply(out, self.character_table[arg,:])
        return out

    def direct_product2(self, *args):
        """
        Return direct product of irrep objects (*args).

        :type *args: molsym.Irrep
        :rtype: NumPy array of shape (n,)
        """
        new_args = [self.irreps.index(arg) for arg in args]
        return self.direct_product(*new_args)

    def contains_symmetric_irrep(self, dp_vector):
        """
        Return True if a direct product contains the totally symmetric irreducible representation.

        :type dp_vector: NumPy array of shape (n,)
        :rtype: bool
        """
        p = np.multiply(dp_vector, self.class_orders)
        return round((p.sum()/(self.order)).real) > 0

    def reduction_coefficients(self, rrep_characters, by_class=True):
        """
        Return reduction coefficients for the characters of a representation.

        :param rrep_characters: Character values as either class-level characters or per-operation characters.
        :type rrep_characters: NumPy array of shape (n,)
        :param by_class: If True, ``rrep_characters`` is interpreted as one value per class.
            If False, ``rrep_characters`` is interpreted as one value per symmetry operation and
            values are averaged within each class before reduction.
        :type by_class: bool
        :return: Integer array with number of occurences of each irrep. in rrep_characters.
        :rtype: NumPy array of shape (len(self.irreps),)
        """
        out = np.zeros(len(self.irreps), dtype=int)
    
        if by_class:
            class_chars = rrep_characters
        else:
            symel_to_class_map = np.array(self.symel_to_class_map)
            class_chars = np.zeros(
                len(self.classes),
                dtype=np.result_type(rrep_characters, float),
            )
    
            for class_idx in range(len(self.classes)):
                inds = np.where(symel_to_class_map == class_idx)[0]
                class_chars[class_idx] = np.mean(rrep_characters[inds])
    
        for irrep_idx, irrep in enumerate(self.irreps):
            chi = self.character_table[irrep_idx, :]
            p = np.multiply(class_chars, self.class_orders)
            p = np.multiply(p, np.conj(chi))
            # <chi, chi> is 1, or 2 for a real irrep joined from a complex-conjugate pair
            norm = np.multiply(self.class_orders, np.abs(chi)**2).sum() / self.order
            out[irrep_idx] = round((p.sum() / self.order).real / norm)

        return out


    def proj_on_dipole(self, dipole, irrep):
        """
        Returns the projected dipole vector

        :rtype: numpy.ndarray 
        """
        dtype = np.result_type(*self.irrep_mats[irrep.symbol], float)
        proj_dipole = np.zeros((irrep.d, irrep.d, 3), dtype=dtype)
        for s, symel in enumerate(self.symels):
            irrmat = self.irrep_mats[irrep.symbol][s]
            proj_dipole += np.conj(irrmat[:, :, None]) * np.dot(symel.rrep, dipole)[None, None, :]
        proj_dipole *= irrep.d / len(self.symels)
        return proj_dipole 
    

    def dipole_components_to_irrep(self):
        """
        Returns dictionary of irreps and their dipole operator components (if any)
      
        :rtype: dict 
        """
        dipole_assignments_by_irrep = {irrep.symbol: [] for irrep in self.irreps}
        if self.pg.family == "K":
            dipole_assignments_by_irrep["P"] = [(0,0), (1,1), (2,2)]
            return dipole_assignments_by_irrep
        if self.pg.is_linear:
            # The component along the molecular axis is Sigma^+ (Sigma_u^+), the other two Pi (Pi_u).
            # As for nonlinear groups, components are only assigned when that axis is x, y or z.
            from molsym.salcs.salc_tools import linear_axis
            axis = np.abs(linear_axis(self))
            along = int(np.argmax(axis))
            if np.isclose(axis[along], 1.0, atol=self.mol.tol):
                sigma, pi = ("Sigma^+", "Pi") if self.pg.family == "C" else ("Sigma_u^+", "Pi_u")
                dipole_assignments_by_irrep[sigma] = [(along, 0)]
                dipole_assignments_by_irrep[pi] = [(xyz, i) for i, xyz in enumerate(k for k in range(3) if k != along)]
            return dipole_assignments_by_irrep
        dip_xyz = np.eye(3)
        assignments = []
        for d, dip in enumerate(dip_xyz):
            for irrep in self.irreps:
                proj_dipole = self.proj_on_dipole(dip, irrep)
                if irrep.complex_pair:
                    # Here P_00 = P_11 projects onto the whole irrep, so it cannot tell the
                    # partners apart: the first component in the irrep is partner 0, the next partner 1
                    if d not in assignments and np.isclose(1, proj_dipole[0, 0][d], atol=self.mol.tol):
                        assignments.append(d)
                        dipole_assignments_by_irrep[irrep.symbol].append((d, len(dipole_assignments_by_irrep[irrep.symbol])))
                    continue
                for xyz in range(0, 3):
                   if xyz in assignments:
                       continue
                   for i in range(irrep.d):
                       for j in range(irrep.d):
                           dipole = proj_dipole[i,j]
                           if np.isclose(1, dipole[xyz], atol=self.mol.tol):
                               assignments.append(xyz)
                               dipole_assignments_by_irrep[irrep.symbol].append((xyz, i))

        #for irrep in self.irreps:
        #    if len(dipole_assignments_by_irrep[irrep.symbol]) > 0:
        #        assert len(dipole_assignments_by_irrep[irrep.symbol]) == irrep.d, "The number of dipole components assigned to an irrep must match the degeneracy!"
        return dipole_assignments_by_irrep

    def dipole_active_irreps(self):
        """
        Returns the set of irrep symbols with nonzero dipole (translational)
        activity. Frame-independent, unlike dipole_components_to_irrep.

        :rtype: set of str
        """
        trans_characters = np.array([np.trace(np.asarray(symel.rrep, dtype=float)) for symel in self.symels])
        coeffs = self.reduction_coefficients(trans_characters, by_class=False)
        return {irrep.symbol for irrep, c in zip(self.irreps, coeffs) if c > 0}

    @property
    def rotational_symmetry_number(self):
        """
        Returns the symmetry number for the rotational partition function.

        :rtype: int
        """
        if self.pg.family == "C":
            if self.pg.n == 0 or self.pg.n is None:
                return 1
            else:
                return self.pg.n
        elif self.pg.family == "D":
            if self.pg.n == 0:
                return 2
            else:
                return 2*self.pg.n
        elif self.pg.family == "S":
            return self.pg.n >> 1
        elif self.pg.family == "T":
            return 12
        elif self.pg.family == "O":
            return 24
        elif self.pg.family == "I":
            return 60

    def subgroup_symtext(self, subgroup_str, operations=None):
        """
        Build a new Symtext for the specified subgroup from the parent Symtext.

        A group can have several subgroups with the same name: C2v has two Cs subgroups,
        one for each mirror plane. Without operations, one of them is chosen. To say which,
        give the Cartesian matrices of the subgroup's symmetry operations.

        :param subgroup_str: Schoenflies symbol of desired subgroup.
        :param operations: 3x3 matrices of the subgroup's symmetry operations, in the frame
            of the molecule this Symtext was built from (the identity may be left out).
            They must be symmetry operations of the molecule and form a group named subgroup_str.
        :type subgroup_str: str
        :type operations: Iterable of NumPy arrays of shape (3,3), optional
        :rtype: molsym.Symtext
        """
        subgroup = PointGroup.from_string(subgroup_str)
        subgroup_symels, subgroup_irreps, subgroup_irrep_mats = pg_to_symels(subgroup.str)
        mult_table = build_mult_table(subgroup_symels)
        if operations is not None:
            operations = self.operations_in_own_frame(operations)
            sgp = [symel_from_matrix(R, self.mol.tol) for R in operations]
            paxis, saxis = canonical_frame_axes(subgroup, *subgroup_axes(subgroup.str, sgp), self.mol.tol)
        elif self.pg.is_linear:
            paxis, saxis = self.linear_subgroup_axes(subgroup)
        elif self.pg.family == "K":
            paxis, saxis = self.atom_subgroup_axes(subgroup)
        else:
            isomorphism = subgroup_by_name(self.symels, self.mult_table, subgroup.str)
            if isomorphism is None:
                raise Exception(f"No {subgroup.str} subgroup found for {self.pg} group")
            sgp = [self.symels[i[1]] for i in isomorphism]
            paxis, saxis = subgroup_axes(subgroup.str, sgp)
        new_mol, reverse_rotate, rotate_to_std = rotate_mol_to_symels(self.mol, paxis, saxis)
        if operations is not None:
            built = [reverse_rotate @ np.asarray(s.rrep, dtype=float) @ rotate_to_std for s in subgroup_symels]
            if not same_operations(built, operations, self.mol.tol):
                raise ValueError(f"The operations given do not form a {subgroup.str} group")
        if not self.is_nonstandard:
            # self.mol is already in self's standard frame, so the way back to the
            # original frame passes through self's own rotation as well.
            reverse_rotate = self.reverse_rotate @ reverse_rotate
            rotate_to_std = rotate_to_std @ self.rotate_to_std
        new_mol.tol = self.mol.tol
        atom_map = get_atom_mapping(new_mol, subgroup_symels)
        return Symtext(new_mol, rotate_to_std, reverse_rotate, subgroup, subgroup_symels, atom_map, mult_table, subgroup_irreps, subgroup_irrep_mats, self.complex_irreps)
    
    def operations_in_own_frame(self, operations):
        """
        Cartesian symmetry operations given in the frame of the molecule this Symtext was
        built from, in the frame of self.mol instead. Duplicates are dropped and the identity
        is added if it is missing.

        :type operations: Iterable of NumPy arrays of shape (3,3)
        :rtype: List[NumPy array of shape (3,3)]
        """
        ops = [np.asarray(R, dtype=float).reshape(3, 3) for R in operations]
        if not self.is_nonstandard:
            Q = np.asarray(self.rotate_to_std, dtype=float)
            ops = [Q @ R @ Q.T for R in ops]
        out = [np.eye(3)]
        for R in ops:
            if not any(np.allclose(R, S, atol=self.mol.tol) for S in out):
                out.append(R)
        return out

    def atom_subgroup_axes(self, subgroup):
        """
        Primary and secondary axes for a subgroup of Kh (a single atom).

        Every point group leaves an atom at the origin in place, so any orientation of the
        subgroup works; its z and x axes are taken along those of the atom's frame.

        :type subgroup: molsym.symtext.point_group.PointGroup
        :return: Primary and secondary axes
        :rtype: (NumPy array of shape (3,), NumPy array of shape (3,))
        """
        if subgroup.is_linear or subgroup.family == "K":
            raise ValueError(f"Only finite subgroups of Kh are supported, not {subgroup.str}")
        if subgroup.str in ("C1", "Ci"):
            return np.zeros(3), np.zeros(3)
        return np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])

    def linear_subgroup_axes(self, subgroup):
        """
        Primary and secondary axes for a finite subgroup of a linear point group.

        Linear symmetry elements are abstract, so the subgroup is oriented from the
        molecule instead: its principal axis is the molecular axis, and its secondary
        axis is any direction perpendicular to it (rotation about the molecular axis
        is a symmetry, so every perpendicular direction is equivalent). Cs is the
        exception: its mirror is placed to contain the molecular axis (a sigma_v,
        which every linear molecule has), so its normal is perpendicular to the axis.
        A subgroup the molecule does not have fails in get_atom_mapping.

        :type subgroup: molsym.symtext.point_group.PointGroup
        :return: Primary and secondary axes
        :rtype: (NumPy array of shape (3,), NumPy array of shape (3,))
        """
        from molsym.salcs.salc_tools import linear_axis
        if subgroup.str in ("C1", "Ci"):
            return np.zeros(3), np.zeros(3)
        axis = linear_axis(self)
        perp = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        perp /= np.linalg.norm(perp)
        if subgroup.str == "Cs":
            return perp, axis
        return axis, perp

    def largest_D2h_subgroup(self):
        """
        Build a new Symtext for the largest subgroup of the parent Symtext that is also a subgroup of the D2h point group.
        Some groups may have equivalent order subgroups, if you want a specific one, don't use this function

        :rtype: molsym.Symtext
        """
        D2h_subgroups = ["D2h", "D2", "C2v", "C2h", "Cs", "C2", "Ci", "C1"]
        for i in D2h_subgroups:
            try:
                return self.subgroup_symtext(i)
            except:
                pass
