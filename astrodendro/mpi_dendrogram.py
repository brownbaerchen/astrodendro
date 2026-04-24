# Licensed under an MIT open source license - see LICENSE
"""
Parallel dendrogram computation using MPI.

This module provides a preliminary parallel implementation of dendrogram
computation using ``mpi4py``.  The high-level algorithm is:

1. **Distribute** – split the input array along axis 0, one contiguous slab
   per MPI rank.
2. **Local compute** – each rank calls :meth:`~astrodendro.Dendrogram.compute`
   on its own slab in parallel.
3. **Gather** – all local dendrograms are sent to rank 0.
4. **Successive merge** – rank 0 iteratively merges adjacent local dendrograms
   (left with right) until the single global dendrogram is obtained.

The merge step re-runs :meth:`~astrodendro.Dendrogram.compute` on the
combined data of two adjacent slabs.  This is correct by construction and
simple to reason about; optimising the merge to avoid redundant re-computation
is left as future work.

Usage::

    mpirun -n 4 python -c "
    import numpy as np
    from astrodendro.mpi_dendrogram import compute_parallel
    data = np.random.random((40, 40))
    d = compute_parallel(data, min_value=0.5)
    if d is not None:
        print(d)
    "

Notes
-----
Requires ``mpi4py`` to be installed::

    pip install mpi4py

The function :func:`compute_parallel` returns the global
:class:`~astrodendro.Dendrogram` on rank 0 and ``None`` on all other ranks.
"""

import numpy as np

from .dendrogram import Dendrogram
from . import pruning


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def _merge_adjacent_dendrograms(
    left_d,
    right_d,
    min_value,
    min_delta=0,
    min_npix=0,
    is_independent=None,
):
    """
    Merge two adjacent local dendrograms into a single dendrogram.

    *left_d* covers the lower row indices and *right_d* covers the
    immediately adjacent higher row indices along axis 0.  The function
    concatenates the two data arrays and runs
    :meth:`~astrodendro.Dendrogram.compute` on the result, which
    guarantees that the merged dendrogram is identical to the one that a
    serial run on the combined data would produce.

    Parameters
    ----------
    left_d : :class:`~astrodendro.Dendrogram`
        Dendrogram computed on the lower slab.
    right_d : :class:`~astrodendro.Dendrogram`
        Dendrogram computed on the adjacent upper slab.
    min_value : float
        The minimum data value used during the original computation.
    min_delta : float, optional
        Forwarded to :meth:`~astrodendro.Dendrogram.compute`.
    min_npix : int, optional
        Forwarded to :meth:`~astrodendro.Dendrogram.compute`.
    is_independent : callable or list of callables, optional
        Forwarded to :meth:`~astrodendro.Dendrogram.compute`.

    Returns
    -------
    :class:`~astrodendro.Dendrogram`
        The merged dendrogram covering both slabs.
    """
    combined_data = np.concatenate([left_d.data, right_d.data], axis=0)
    return Dendrogram.compute(
        combined_data,
        min_value=min_value,
        min_delta=min_delta,
        min_npix=min_npix,
        is_independent=is_independent,
    )


# ---------------------------------------------------------------------------
# Main parallel entry point
# ---------------------------------------------------------------------------


def compute_parallel(
    data,
    min_value="min",
    min_delta=0,
    min_npix=0,
    is_independent=None,
    verbose=False,
):
    """
    Compute a dendrogram in parallel using MPI.

    Distributes *data* along axis 0 across all MPI ranks, computes local
    dendrograms in parallel, gathers them on rank 0, and successively merges
    adjacent local dendrograms to recover the global dendrogram that an
    equivalent serial run would produce.

    Parameters
    ----------
    data : :class:`numpy.ndarray`
        The N-dimensional dataset to compute the dendrogram on.  Every rank
        must pass the **full** array; the function performs the data
        distribution internally.
    min_value : float or ``"min"``, optional
        Minimum data value threshold.  Passed to
        :meth:`~astrodendro.Dendrogram.compute`.
    min_delta : float, optional
        Minimum height for an independent leaf.  Passed to
        :meth:`~astrodendro.Dendrogram.compute`.
    min_npix : int, optional
        Minimum pixel count for an independent leaf.  Passed to
        :meth:`~astrodendro.Dendrogram.compute`.
    is_independent : callable or list of callables, optional
        Custom independence criteria.  Passed to
        :meth:`~astrodendro.Dendrogram.compute`.
    verbose : bool, optional
        Print progress messages on rank 0.

    Returns
    -------
    :class:`~astrodendro.Dendrogram` or ``None``
        The global dendrogram on rank 0; ``None`` on all other ranks.

    Raises
    ------
    ImportError
        If ``mpi4py`` is not installed.
    ValueError
        If *data* has fewer rows (along axis 0) than MPI ranks, making it
        impossible to give every rank at least one row.

    Notes
    -----
    Run your script with ``mpirun``/``mpiexec``::

        mpirun -n 4 python my_script.py

    The merge step currently re-runs
    :meth:`~astrodendro.Dendrogram.compute` on the combined slab data for
    each pair of adjacent local results.  This is correct but does not yet
    exploit the pre-computed local structures to speed up the boundary
    region; that optimisation is planned for a future version.
    """
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise ImportError(
            "mpi4py is required for parallel dendrogram computation. "
            "Install it with: pip install mpi4py"
        ) from exc

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ------------------------------------------------------------------
    # Resolve min_value consistently on all ranks
    # ------------------------------------------------------------------
    if min_value == "min":
        if rank == 0:
            min_value = float(np.min(data[np.isfinite(data)]) - 1)
        min_value = comm.bcast(min_value, root=0)

    # ------------------------------------------------------------------
    # Distribute data along axis 0
    # ------------------------------------------------------------------
    nrows = data.shape[0]
    if nrows < size:
        raise ValueError(
            f"Data has {nrows} rows along axis 0, but {size} MPI ranks were "
            "requested.  Each rank must receive at least one row."
        )

    base = nrows // size
    remainder = nrows % size
    chunk_sizes = [base + (1 if i < remainder else 0) for i in range(size)]
    offsets = [sum(chunk_sizes[:i]) for i in range(size)]

    start = offsets[rank]
    end = start + chunk_sizes[rank]
    local_data = data[start:end]

    if verbose and rank == 0:
        print(
            f"[rank 0] Computing local dendrogram on rows {start}:{end} "
            f"(chunk size {chunk_sizes[rank]})"
        )

    # ------------------------------------------------------------------
    # Local dendrogram computation (runs in parallel across ranks)
    # ------------------------------------------------------------------
    local_d = Dendrogram.compute(
        local_data,
        min_value=min_value,
        min_delta=min_delta,
        min_npix=min_npix,
        is_independent=is_independent,
        verbose=False,
    )

    # ------------------------------------------------------------------
    # Gather all local dendrograms on rank 0
    # ------------------------------------------------------------------
    all_local = comm.gather(local_d, root=0)

    if rank != 0:
        return None

    # ------------------------------------------------------------------
    # Successive merge on rank 0
    # ------------------------------------------------------------------
    if verbose:
        print("[rank 0] Merging local dendrograms …")

    result = all_local[0]
    for i in range(1, size):
        if verbose:
            print(f"[rank 0]   merging chunk {i} …")
        result = _merge_adjacent_dendrograms(
            result,
            all_local[i],
            min_value=min_value,
            min_delta=min_delta,
            min_npix=min_npix,
            is_independent=is_independent,
        )

    if verbose:
        print(
            f"[rank 0] Done. Global dendrogram has "
            f"{len(result.leaves)} leaves and {len(result.trunk)} trunk item(s)."
        )

    return result
