import numpy as np
import molsym
#from .SymmetryEquivalentIC import *
from .salc import SALC, SALCs
from .cartesian_coordinates import CartesianCoordinates, LinearCartesian

def project_out_Eckart(eckart_conditions, new_vector):
    """
    Projects out Eckart conditions from the given vector.

    :type eckart_conditions: NumPy array of shape (m,n)
    :type new_vector: NumPy array of shape (n,)
    :rtype: NumPy array of shape (n,)
    """
    for i in range(eckart_conditions.shape[0]):
        new_vector -= np.dot(eckart_conditions[i,:], new_vector) * eckart_conditions[i,:]
    return new_vector

def eckart_conditions(symtext, translational=True, rotational=True):
    """
    Produces a matrix of the Eckart conditions.

    :type symtext: molsym.Symtext
    :rtype: NumPy array of shape (m,n)
    """
    # TODO Needs some cleaning up
    mol = symtext.mol
    natoms = mol.natoms
    rx, ry, rz = np.zeros(3*natoms), np.zeros(3*natoms), np.zeros(3*natoms)
    x, y, z = np.zeros(3*natoms), np.zeros(3*natoms), np.zeros(3*natoms)
    moit = molsym.symtools.calcmoit(symtext.mol)
    evals, evec = np.linalg.eigh(moit)
    for i in range(natoms):
        smass = np.sqrt(mol.masses[i])
        x[3 * i + 0] = smass
        y[3 * i + 1] = smass
        z[3 * i + 2] = smass
        atomx, atomy, atomz = mol.coords[i, 0], mol.coords[i, 1], mol.coords[i, 2]
        tval0 = atomx * evec[0,0] + atomy * evec[1,0] + atomz * evec[2, 0];
        tval1 = atomx * evec[0,1] + atomy * evec[1,1] + atomz * evec[2, 1];
        tval2 = atomx * evec[0,2] + atomy * evec[1,2] + atomz * evec[2, 2];
        rx[3 * i + 0] = (tval1 * evec[0,2] - tval2 * evec[0,1]) * smass
        rx[3 * i + 1] = (tval1 * evec[1,2] - tval2 * evec[1,1]) * smass
        rx[3 * i + 2] = (tval1 * evec[2,2] - tval2 * evec[2,1]) * smass

        ry[3 * i + 0] = (tval2 * evec[0,0] - tval0 * evec[0,2]) * smass
        ry[3 * i + 1] = (tval2 * evec[1,0] - tval0 * evec[1,2]) * smass
        ry[3 * i + 2] = (tval2 * evec[2,0] - tval0 * evec[2,2]) * smass

        rz[3 * i + 0] = (tval0 * evec[0,1] - tval1 * evec[0,0]) * smass
        rz[3 * i + 1] = (tval0 * evec[1,1] - tval1 * evec[1,0]) * smass
        rz[3 * i + 2] = (tval0 * evec[2,1] - tval1 * evec[2,0]) * smass
    t = np.vstack((x,y,z))
    t /= np.linalg.norm(t, axis=1)[:,None]
    if natoms == 1:
        # A single atom has no rotations, also when described by a finite subgroup of Kh
        r = np.zeros((0, 3*natoms))
    # A linear molecule has no rotation about its axis, also when described by a finite subgroup
    elif symtext.pg.is_linear or np.isclose(evals[0], 0.0, atol=symtext.mol.tol):
        r = np.vstack((ry,rz)) # rx is zero
    else:
        r = np.vstack((rx,ry,rz))
    r /= np.linalg.norm(r, axis=1)[:,None]
    both = np.vstack((t,r))
    if not np.isclose(both @ both.T,np.eye(both.shape[0])).all():
        print(both)
        raise Exception("Eckart conditions not orthogonal")
    if translational and rotational:
        return np.vstack((t,r))
    elif translational:
        return t
    elif rotational:
        return r
    else:
        raise Exception("Calling this function is rather silly if you don't want either output...")

def atom_cartesian_salcs(symtext, fxn_set, project_Eckart="both"):
    """
    SALCs of Cartesian displacements for a single atom (Kh).

    Kh has no discrete symmetry elements to project with. An atom's x, y and z
    displacements are the three components of P, and they are pure translations,
    so projecting out translations leaves no SALCs.

    :type symtext: molsym.Symtext
    :type fxn_set: molsym.salcs.CartesianCoordinates or LinearCartesian
    :type project_Eckart: str or None
    :rtype: molsym.SALCs
    """
    if not isinstance(fxn_set, (CartesianCoordinates, LinearCartesian)):
        raise NotImplementedError(f"Kh SALCs are only implemented for Cartesian coordinates, not {type(fxn_set).__name__}.")
    if project_Eckart not in ("both", "translational", "rotational", None):
        raise ValueError(f"Invalid value for project_Eckart: {project_Eckart!r}. Must be 'both', 'translational', 'rotational', or None.")
    salcs = SALCs(symtext, fxn_set)
    if project_Eckart not in ("both", "translational"):
        p_idx = [irrep.symbol for irrep in symtext.irreps].index("P")
        for xyz in range(3):
            salcs.addnewSALC(SALC(np.eye(3)[xyz], symtext.irreps[p_idx], 0, xyz, 0, 1.0), p_idx)
    salcs.finish_building()
    return salcs

def ProjectionOp(symtext, fxn_set, project_Eckart="both"):
    """
    Projection operator: projects the functions in fxn_set into SALCs.

    :type symtext: molsym.Symtext
    :type fxn_set: molsym.FunctionSet
    :param project_Eckart: Only applies when fxn_set is CartesianCoordinates.
        'both' projects out both translations and rotations (default), None
        projects out neither, and 'translational' or 'rotational' projects
        out only that subset of the Eckart conditions.
    :type project_Eckart: str or None
    :rtype: molsym.SALCs
    """

    if symtext.pg.family == "K":
        return atom_cartesian_salcs(symtext, fxn_set, project_Eckart)

    if symtext.mol.natoms == 1:
        # A single atom has no rotations to project out
        project_Eckart = {"both": "translational", "rotational": None}.get(project_Eckart, project_Eckart)

    numred = len(fxn_set)
    salcs = SALCs(symtext, fxn_set)
    orthogonalize = isinstance(fxn_set, CartesianCoordinates) or isinstance(fxn_set, LinearCartesian)
    for ir, irrep in enumerate(symtext.irreps):
        #print(f"HERE: {irrep}")
        if symtext.pg.is_linear:
            irrmat = irrep
        else:
            irrmat = symtext.irrep_mats[irrep.symbol]
        for se_fxn_set in fxn_set.SE_fxns:
            equivcoord = min(se_fxn_set)
            salc = np.zeros((irrep.d, irrep.d, numred))
            if symtext.complex:
                salc = np.zeros((irrep.d, irrep.d, numred), dtype=np.complex128)
            for sidx in range(len(symtext)):
                salc = fxn_set.special_function(salc, equivcoord, sidx, irrmat)
            salc *= irrep.d/symtext.order
            if isinstance(fxn_set, LinearCartesian):
                salc = fxn_set.to_molecular_frame(salc)
            # Project out Eckart conditions when constructing SALCs of Cartesian displacements
            if (isinstance(fxn_set, CartesianCoordinates) or isinstance(fxn_set, LinearCartesian)) and project_Eckart is not None:
                if project_Eckart == "both":
                    eckart_cond = eckart_conditions(symtext)
                elif project_Eckart == "translational":
                    eckart_cond = eckart_conditions(symtext, translational=True, rotational=False)
                elif project_Eckart == "rotational":
                    eckart_cond = eckart_conditions(symtext, translational=False, rotational=True)
                else:
                    raise ValueError(f"Invalid value for project_Eckart: {project_Eckart!r}. Must be 'both', 'translational', 'rotational', or None.")
                for i in range(irrep.d):
                    for j in range(irrep.d):
                        if not np.allclose(salc[i,j,:], np.zeros(salc[i,j,:].shape), atol=salcs.tol):
                            salc[i,j,:] = project_out_Eckart(eckart_cond, salc[i,j,:])
            # For an irrep joined from a complex-conjugate pair, P_00 = P_11 and P_01 = -P_10,
            # so column j=0 already holds both partners; the other column would repeat them
            # under the wrong partner index.
            columns = range(1) if irrep.complex_pair else range(irrep.d)
            # The partners in one column are scaled together, so they keep transforming into each
            # other by the irrep matrices. Normalizing each alone would break that whenever the
            # function set's representation is not orthogonal (e.g. polynomials under a C3), where
            # partners from one column differ in length. Each column is scaled so its first nonzero
            # partner is normalized; for an orthogonal representation all its partners then are.
            # (LinearCartesian fills one partner per column, which is then simply normalized.)
            nonzero = np.array([[not np.allclose(salc[i,j,:], 0, atol=salcs.tol) for j in range(irrep.d)]
                                for i in range(irrep.d)])
            column_norms = [np.linalg.norm(salc[np.argmax(nonzero[:,j]), j, :]) for j in range(irrep.d)]
            # Add SALCs to SALC object
            for i in range(irrep.d):
                for j in columns:
                    if nonzero[i,j]:
                        gamma = 1.0/column_norms[j]
                        salc[i,j,:] = salc[i,j,:] * gamma
                        s = SALC(salc[i,j,:], irrep, equivcoord, i, j, gamma)
                        salcs.addnewSALC(s, ir)
    # Build convenience SALC data structures
    salcs.finish_building(orthogonalize=orthogonalize)
    return salcs

def ProjectOnObject(symtext, fxn_set, manual_proj):
    """
    Projection operator: projects the functions in fxn_set into SALCs.

    :type symtext: molsym.Symtext
    :type fxn_set: molsym.FunctionSet
    :rtype: molsym.SALCs
    """
    numred = len(fxn_set)
    salcs = SALCs(symtext, fxn_set)
    list_salc_ids = []
    index_for_irrep = []
    print("Projecting on user-specified SALCs to determine what irreps they belong to")
    for r, row in enumerate(manual_proj):
        if isinstance(fxn_set, LinearCartesian):
            # special_function works in the local (axis along z) frame
            row = (np.reshape(row, (-1, 3)) @ fxn_set.frame.T).flatten()
        best_irrep = None
        best_norm = 0.0

        for irrep in symtext.irreps:
            if symtext.pg.is_linear:
                irrmat = None
            else:
                irrmat = symtext.irrep_mats[irrep.symbol]

            dtype = np.complex128 if symtext.complex else float
            total_big_salc = np.zeros((irrep.d, irrep.d, numred), dtype=dtype)

            for se_fxn_set in fxn_set.SE_fxns:
                #if not np.any(np.abs(row[se_fxn_set]) > 1e-4):
                if not np.any(np.abs(row[se_fxn_set]) > symtext.mol.tol):
                    continue

                big_salc = np.zeros((irrep.d, irrep.d, numred), dtype=dtype)

                for equivcoord in se_fxn_set:
                    salc = np.zeros((irrep.d, irrep.d, numred), dtype=dtype)

                    for sidx in range(len(symtext)):
                        salc = fxn_set.special_function(salc,equivcoord,sidx,irrmat)

                    salc *= irrep.d / symtext.order
                    big_salc += salc * row[equivcoord]

                total_big_salc += big_salc

            proj_norm = np.linalg.norm(total_big_salc)

            if proj_norm > best_norm:
                best_norm = proj_norm
                best_irrep = irrep.symbol

        #if best_irrep is not None and best_norm > 1e-6:
        if best_irrep is not None and best_norm > symtext.mol.tol:
            list_salc_ids.append(best_irrep)
            index_for_irrep.append(r)
    salcs.finish_building()

    salcs.manual_proj_irreps = list_salc_ids
    salcs.manual_proj_indices = index_for_irrep
    return salcs
