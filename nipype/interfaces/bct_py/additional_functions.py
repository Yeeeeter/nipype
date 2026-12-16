import numpy as np



def matrix_check(mat : np.ndarray, square_check : bool, symmetry_check : bool, binary_check : bool, dimension : int) -> list:
    """
    Parameters
    ----------
    mat np.ndarray:
        matrix to be checked
    square_check : bool
        should matrix be checked to be of equal size
    symmetry_check : bool
        should matrix be checked for symmetry
    binary_check : bool
        should matrix be checked to be binary
    dimension : int
        check the number of dimensions

    Returns
    -------

    passed : list
        did matrix pass the tests

    There are no incompatible checks, therefor no checks in this regard
    """
    out = []
    if dimension and mat.ndim != dimension:
        out.append("Dimension mismatch")
    if square_check:
        s = mat.shape[0]
        miss = [1 for i in mat.shape if i != s]
        if miss:
            out.append("Square mismatch")
    if symmetry_check:
        if not np.equal(mat, mat.T).all():
            out.append("Symmetry mismatch")

    if binary_check:
        miss = [i for i in mat.flatten() if not (i in [0,1])]
        if miss:
            out.append("Binary mismatch")

    if not (mat and square_check and symmetry_check and binary_check and dimension):
        out.append("No parameters provided")

    return out

