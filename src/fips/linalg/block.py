"""
Block diagonal matrices: a form on each diagonal block, zeros between.

A :class:`BlockDiagonalOperator` is one of the forms of :mod:`fips.linalg`.
A covariance whose blocks are independent (a flux block and a bias block, say)
keeps each block in its own form, so it costs what its blocks do.
"""

from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.linalg import block_diag

from fips.linalg.forms import (
    DenseOperator,
    DiagonalOperator,
    LinearOperator,
    _as_array,
    as_linear_operator,
)


class BlockDiagonalOperator(LinearOperator):
    """
    A square matrix made of forms on its diagonal blocks, zero between them.

    A covariance whose blocks are independent (a flux block with Kronecker
    factors and a diagonal bias block, say) keeps each block in its own form:
    products, solves, the diagonal and the log-determinant go block by block,
    and the full matrix is formed only by :meth:`dense`.

    Parameters
    ----------
    blocks : sequence of LinearOperator, SciPy sparse matrix or 2D array
        The diagonal blocks, in order, each square. A form is kept as it is
        (it holds its own copy; a block diagonal one is replaced by its blocks); an array or a sparse matrix is copied, as
        :func:`as_linear_operator` does.

    Raises
    ------
    ValueError
        If there is no block or a block is not square.

    Examples
    --------
    >>> import numpy as np
    >>> from fips.linalg import BlockDiagonalOperator, DiagonalOperator
    >>> S = BlockDiagonalOperator(
    ...     [np.array([[2.0, 1.0], [1.0, 2.0]]), DiagonalOperator([4.0])]
    ... )
    >>> S.dense()
    array([[2., 1., 0.],
           [1., 2., 0.],
           [0., 0., 4.]])
    >>> S.solve(np.array([3.0, 3.0, 4.0]))
    array([1., 1., 1.])
    """

    blocks: tuple[LinearOperator, ...]
    """The diagonal blocks, each in its own form."""

    def __init__(self, blocks):
        forms = []
        for b in blocks:
            form = as_linear_operator(b)
            # a block diagonal block is its own blocks, so sums of equal offsets stay block diagonal
            forms.extend(
                form.blocks if isinstance(form, BlockDiagonalOperator) else [form]
            )
        if not forms:
            raise ValueError("A BlockDiagonalOperator needs at least one block.")
        for form in forms:
            if form.shape[0] != form.shape[1]:
                raise ValueError(f"Each block must be square; got shape {form.shape}.")
        self.blocks = tuple(forms)
        self._offsets = np.concatenate([[0], np.cumsum([f.shape[0] for f in forms])])
        n = int(self._offsets[-1])
        super().__init__((n, n))

    def _parts(self):
        """Yield each block with the slice of rows it covers."""
        for k, form in enumerate(self.blocks):
            yield form, slice(int(self._offsets[k]), int(self._offsets[k + 1]))

    def _matmat(self, X):
        """Return ``self @ X``, block by block."""
        out = np.empty((self.shape[0], X.shape[1]))
        if sp.issparse(X):
            X = sp.csr_array(X)
        for form, rows in self._parts():
            part = X[rows]
            csr = form._csr()
            if sp.issparse(part) and csr is not None:  # sparse times sparse
                out[rows] = _as_array(csr @ part)
            else:  # a dense form densifies, a Kronecker one goes by columns
                out[rows] = _as_array(form._matmat(part))
        return out

    def _transpose(self):
        """Return the transpose: each block transposed."""
        return BlockDiagonalOperator([form._transpose() for form in self.blocks])

    def _elementwise(self, func):
        """Return the form with `func` applied to each block."""
        return BlockDiagonalOperator([form._elementwise(func) for form in self.blocks])

    def _select(self, rows, cols):
        """
        Return the entries at `rows` and `cols`.

        The same rows and columns that keep each block's rows together (in
        any order of blocks, and any order within one) keep the blocks: a
        block diagonal form, or the one block that is left. Any other
        selection is dense, from the entries of the blocks it reaches.
        """
        rows = np.asarray(rows, dtype=np.intp)
        if np.array_equal(rows, cols) and (rows >= 0).all():
            owner = np.searchsorted(self._offsets, rows, side="right") - 1
            starts = np.flatnonzero(np.diff(owner, prepend=-1))  # where each run begins
            runs = owner[starts]
            if len(np.unique(runs)) == len(runs):  # each block's rows stay together
                kept = []
                for k in runs:
                    mine = rows[owner == k] - self._offsets[k]
                    kept.append(self.blocks[k]._select(mine, mine))
                return kept[0] if len(kept) == 1 else BlockDiagonalOperator(kept)
        # any other selection: the entries of each pair of blocks that is on the diagonal, zeros between
        cols = np.asarray(cols, dtype=np.intp)
        out = np.zeros((len(rows), len(cols)))
        for k, (form, span) in enumerate(self._parts()):
            mine_r = np.flatnonzero(
                np.searchsorted(self._offsets, rows, side="right") - 1 == k
            )
            mine_c = np.flatnonzero(
                np.searchsorted(self._offsets, cols, side="right") - 1 == k
            )
            if len(mine_r) and len(mine_c):
                kept = form._select(
                    rows[mine_r] - span.start, cols[mine_c] - span.start
                )
                out[np.ix_(mine_r, mine_c)] = kept.dense()
        return DenseOperator._adopt(out)

    def _add(self, other):
        """Return ``self + other`` block by block when `other` is diagonal or block diagonal on the same rows, else None."""
        if isinstance(other, BlockDiagonalOperator) and np.array_equal(
            other._offsets, self._offsets
        ):
            parts = other.blocks
        elif isinstance(other, DiagonalOperator):
            parts = [
                DiagonalOperator._adopt(other.values[rows]) for _, rows in self._parts()
            ]
        else:
            return None
        return BlockDiagonalOperator(
            [a + b for a, b in zip(self.blocks, parts, strict=True)]
        )

    def _csr(self):
        """Return the form as a CSR array, if every block is sparse or diagonal."""
        parts = [form._csr() for form in self.blocks]
        if any(part is None for part in parts):
            return None
        return sp.csr_array(sp.block_diag(parts, format="csr"))

    def dense(self) -> np.ndarray:
        """Return the form as a dense NumPy array."""
        return block_diag(*(form.dense() for form in self.blocks))

    def diagonal(self) -> np.ndarray:
        """Return the main diagonal, block by block."""
        return np.concatenate([form.diagonal() for form in self.blocks])

    def solve(self, B) -> np.ndarray:
        """
        Solve ``self @ X = B`` block by block (see :meth:`LinearOperator.solve`).

        Parameters
        ----------
        B : array-like, SciPy sparse matrix or LinearOperator
            The right-hand side: a vector, or a matrix with as many rows as the
            form.

        Returns
        -------
        np.ndarray
            ``X``, dense, with the shape of `B`.
        """
        B = _as_array(B)
        X = np.empty(B.shape)
        for form, rows in self._parts():
            X[rows] = form.solve(B[rows])
        return X

    def _solver(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return the blocks' substitutions, each factored once (see :meth:`LinearOperator._solver`)."""
        parts = [(form._solver(), rows) for form, rows in self._parts()]

        def solve(B) -> np.ndarray:
            """Return ``self^-1 B``, block by block."""
            B = _as_array(B)
            X = np.empty(B.shape)
            for substitute, rows in parts:
                X[rows] = substitute(B[rows])
            return X

        return solve

    def logdet(self) -> float:
        """Return the sum of the blocks' log-determinants."""
        return float(sum(form.logdet() for form in self.blocks))

    def _correlation_condition(self) -> float:
        """Return the largest condition number of its blocks (see :meth:`LinearOperator._correlation_condition`)."""
        return max(block._correlation_condition() for block in self.blocks)

    def sqrt(self) -> "BlockDiagonalOperator":
        """Return the square root of each block."""
        return BlockDiagonalOperator([form.sqrt() for form in self.blocks])

    def _make_root(self) -> tuple["_BlockRoot", bool]:
        """Return the roots of the blocks, each as its own form draws, side by side, and whether one is singular."""
        roots = [form._root for form in self.blocks]
        return _BlockRoot(roots), any(form._root_singular for form in self.blocks)

    def _whiten(self, X: np.ndarray, transpose: bool = False) -> np.ndarray:
        """Return the solve with this root (each block a root, from :meth:`sqrt`) block by block (see :meth:`LinearOperator._whiten`)."""
        return np.concatenate(
            [form._whiten(X[rows], transpose) for form, rows in self._parts()]
        )


def _block_diagonal(forms: Sequence[LinearOperator]) -> LinearOperator:
    """Return the block diagonal matrix of `forms`, each kept in its own form: one form as it is, and diagonal ones as one diagonal."""
    if len(forms) == 1:
        return forms[0]
    if all(isinstance(form, DiagonalOperator) for form in forms):
        return DiagonalOperator._adopt(np.concatenate([f.diagonal() for f in forms]))
    return BlockDiagonalOperator(forms)


class _BlockRoot(LinearOperator):
    """
    The root of a :class:`BlockDiagonalOperator`: the roots of its blocks, diagonal block by block.

    A block's root may be rectangular (a Kronecker block on a subset of its
    grid has more columns than rows), so this is ``n x r`` and the draw of
    block ``k`` uses the next ``r_k`` normals, in the blocks' order. Its
    transpose (``r x n``) is the roots' transposes, block by block.
    """

    def __init__(self, roots):
        self._roots = tuple(roots)
        self._cols = np.concatenate([[0], np.cumsum([R.shape[1] for R in roots])])
        super().__init__((sum(R.shape[0] for R in roots), int(self._cols[-1])))

    def _matmat(self, X):
        """Return ``R @ X``: each block's root times its rows of `X`."""
        X = _as_array(X)
        return np.concatenate(
            [
                _as_array(R.matmat(X[self._cols[k] : self._cols[k + 1]]))
                for k, R in enumerate(self._roots)
            ]
        )

    def _transpose(self):
        """Return ``R^T``: the roots' transposes, block by block."""
        return _BlockRoot([R._transpose() for R in self._roots])
