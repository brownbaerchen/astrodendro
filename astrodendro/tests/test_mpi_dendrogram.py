# Licensed under an MIT open source license - see LICENSE
"""
Tests for parallel dendrogram computation.

These tests verify that the parallel (MPI-based) algorithm produces
dendrograms that are identical to the serial result.  The tests exercise
``_merge_adjacent_dendrograms`` directly, so they do **not** require
``mpi4py`` or a multi-rank MPI environment.  A separate section covers the
full ``compute_parallel`` function, which is skipped when ``mpi4py`` is not
installed.
"""

import numpy as np
import pytest

from .. import Dendrogram
from ..mpi_dendrogram import _merge_adjacent_dendrograms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _simulate_parallel(data, n_chunks, **kwargs):
    """
    Simulate the parallel algorithm without MPI.

    Splits *data* into *n_chunks* contiguous slabs along axis 0, computes a
    local dendrogram on each slab, then successively merges adjacent results
    with ``_merge_adjacent_dendrograms``.

    Returns the final merged :class:`~astrodendro.Dendrogram`.
    """
    nrows = data.shape[0]
    if nrows < n_chunks:
        pytest.skip(f"Data has {nrows} rows but {n_chunks} chunks requested")

    base = nrows // n_chunks
    remainder = nrows % n_chunks
    sizes = [base + (1 if i < remainder else 0) for i in range(n_chunks)]
    offsets = [sum(sizes[:i]) for i in range(n_chunks)]

    # Resolve min_value once so both the local and merge calls use the same value
    min_value = kwargs.get("min_value", "min")
    if min_value == "min":
        min_value = float(np.min(data[np.isfinite(data)]) - 1)
    kwargs = dict(kwargs, min_value=min_value)

    local_dendrograms = []
    for i in range(n_chunks):
        s = offsets[i]
        slab = data[s: s + sizes[i]]
        local_dendrograms.append(Dendrogram.compute(slab, **kwargs))

    result = local_dendrograms[0]
    for i in range(1, n_chunks):
        result = _merge_adjacent_dendrograms(result, local_dendrograms[i], **kwargs)

    return result


def _assert_dendrograms_equal(reference, result):
    """
    Assert that two dendrograms represent the same structure.

    Checks that:
    * The index maps are identical (same integer values at every pixel).
    * The number of structures, leaves, and trunk elements match.
    """
    np.testing.assert_array_equal(
        reference.index_map,
        result.index_map,
        err_msg="index_map values differ between reference and merged dendrogram",
    )
    assert len(reference) == len(result), (
        f"Number of structures: reference={len(reference)}, merged={len(result)}"
    )
    assert len(reference.leaves) == len(result.leaves), (
        f"Number of leaves: reference={len(reference.leaves)}, merged={len(result.leaves)}"
    )
    assert len(reference.trunk) == len(result.trunk), (
        f"Trunk size: reference={len(reference.trunk)}, merged={len(result.trunk)}"
    )


# ---------------------------------------------------------------------------
# 1-D tests
# ---------------------------------------------------------------------------

class TestMerge1D:
    """Merge tests on one-dimensional data."""

    def test_single_peak_left_of_boundary(self):
        """One peak entirely in the left slab; right slab is flat."""
        data = np.array([0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_single_peak_right_of_boundary(self):
        """One peak entirely in the right slab; left slab is flat."""
        data = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0])
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_two_independent_peaks(self):
        """Two independent peaks, one in each slab."""
        data = np.array([0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0])
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_peak_straddles_boundary(self):
        """A single broad peak that straddles the chunk boundary."""
        data = np.array([0.0, 0.0, 2.0, 5.0, 8.0, 7.0, 3.0, 0.0, 0.0, 0.0])
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        # Split so the boundary falls inside the peak
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_two_peaks_connected_across_boundary(self):
        """Two peaks connected through a saddle that sits on the boundary."""
        data = np.array([0.0, 8.0, 4.0, 3.0, 4.0, 7.0, 0.0])
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_flat_data(self):
        """All values equal – should produce no structures."""
        data = np.zeros(10)
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_three_chunks(self):
        """Three-way split of 1D data."""
        data = np.array([0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 4.0, 0.0])
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=3, **params)
        _assert_dendrograms_equal(ref, res)

    def test_four_chunks(self):
        """Four-way split; tests successive merging over multiple steps."""
        data = np.array([0.0, 5.0, 2.0, 0.0, 0.0, 3.0, 0.0, 6.0,
                         0.0, 0.0, 4.0, 0.0, 0.0, 7.0, 0.0, 0.0])
        params = dict(min_value=0.5, min_delta=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=4, **params)
        _assert_dendrograms_equal(ref, res)


# ---------------------------------------------------------------------------
# 2-D tests
# ---------------------------------------------------------------------------

class TestMerge2D:
    """Merge tests on two-dimensional data."""

    def test_two_isolated_peaks(self):
        """Two well-separated peaks in different halves of the image."""
        data = np.zeros((10, 10))
        data[2, 2] = 5.0
        data[8, 7] = 4.0
        params = dict(min_value=0.5, min_delta=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_peak_exactly_at_boundary(self):
        """Peak pixel sits exactly on the last row of the left slab."""
        # 8 rows, 2 chunks → rows 0-3 (left slab), rows 4-7 (right slab).
        # Row 3 is the last row of the left slab.
        data = np.zeros((8, 8))
        data[3, 4] = 6.0   # peak on last row of left slab
        data[3, 3] = 3.0
        data[3, 5] = 3.0
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_peaks_connected_across_boundary(self):
        """Two peaks in separate slabs connected by a ridge crossing the boundary."""
        data = np.zeros((12, 8))
        # Left-slab peak
        data[2, 3] = 9.0
        # Ridge descending towards boundary
        data[4, 3] = 5.0
        data[5, 3] = 4.0   # boundary row (split at row 6)
        # Right-slab portion of the ridge
        data[6, 3] = 3.5
        data[7, 3] = 3.0
        # Right-slab peak
        data[9, 3] = 8.0
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_peak_straddles_boundary_column(self):
        """Broad 2D peak whose centre lies right on the chunk boundary."""
        data = np.zeros((10, 6))
        # High-value pixels around row 5 (boundary for n_chunks=2)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                data[5 + dr, 3 + dc] = max(0, 6 - abs(dr) - abs(dc))
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_min_npix_filter(self):
        """Tiny 1-pixel blips below min_npix should be pruned in both paths."""
        data = np.zeros((10, 10))
        data[2, 2] = 5.0          # large peak
        data[8, 8] = 5.0          # another large peak
        data[2, 8] = 5.0          # isolated single pixel
        params = dict(min_value=0.5, min_npix=3)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_no_structures(self):
        """Data entirely below min_value → empty dendrogram."""
        data = np.zeros((10, 10))
        params = dict(min_value=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_three_chunks_with_connections(self):
        """Three-chunk split; structures span multiple chunk boundaries."""
        data = np.zeros((12, 8))
        data[1, 4] = 8.0
        data[5, 4] = 7.0
        data[9, 4] = 9.0
        # Connect them with a ridge
        for r in range(1, 12):
            if data[r, 4] == 0.0:
                data[r, 4] = 2.0
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=3, **params)
        _assert_dendrograms_equal(ref, res)

    def test_four_chunks(self):
        """Four-chunk split of a 2D array."""
        np.random.seed(0)
        data = np.zeros((16, 12))
        for r, c in [(2, 2), (6, 9), (10, 4), (14, 10)]:
            data[r, c] = 8.0 + np.random.rand()
        params = dict(min_value=0.5, min_delta=0.5)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=4, **params)
        _assert_dendrograms_equal(ref, res)

    def test_saddle_exactly_at_boundary(self):
        """Two peaks connected; the saddle pixel sits on the slab boundary."""
        # 8 rows → split at row 4
        data = np.zeros((8, 5))
        data[1, 2] = 8.0    # left peak
        data[3, 2] = 4.0    # left slope (row 3 = last row of left slab)
        data[4, 2] = 3.0    # right slope (row 4 = first row of right slab)
        data[6, 2] = 7.0    # right peak
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_multiple_connections_at_boundary(self):
        """Several columns each carry a connection across the boundary."""
        data = np.zeros((8, 6))
        # Three independent peaks, all connected through boundary rows
        for col in (1, 3, 5):
            data[1, col] = 6.0 + col   # peaks in left slab
            data[3, col] = 3.0          # last row of left slab
            data[4, col] = 2.5          # first row of right slab
            data[6, col] = 5.0 + col   # peaks in right slab
        params = dict(min_value=0.5, min_delta=1.0)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_random_2d(self):
        """Random 2D array: merge must reproduce the serial result."""
        rng = np.random.RandomState(42)
        data = rng.uniform(0, 1, (20, 15)).astype(np.float32)
        params = dict(min_value=0.5, min_delta=0.05)
        ref = Dendrogram.compute(data, **params)
        res = _simulate_parallel(data, n_chunks=4, **params)
        _assert_dendrograms_equal(ref, res)


# ---------------------------------------------------------------------------
# 3-D tests  (using the realistic L1448 data cube)
# ---------------------------------------------------------------------------

class TestMerge3D:
    """Merge tests on the bundled 3-D L1448 data cube."""

    @pytest.fixture(scope="class")
    def cube_data(self):
        from ._testdata import data
        return data

    def test_two_chunks_default_params(self, cube_data):
        """Two-chunk split with the standard benchmark parameters."""
        params = dict(min_npix=8, min_delta=0.3, min_value=1.4)
        ref = Dendrogram.compute(cube_data, **params)
        res = _simulate_parallel(cube_data, n_chunks=2, **params)
        _assert_dendrograms_equal(ref, res)

    def test_three_chunks(self, cube_data):
        """Three-chunk split of the 3-D cube."""
        params = dict(min_npix=8, min_delta=0.3, min_value=1.4)
        ref = Dendrogram.compute(cube_data, **params)
        res = _simulate_parallel(cube_data, n_chunks=3, **params)
        _assert_dendrograms_equal(ref, res)

    def test_four_chunks(self, cube_data):
        """Four-chunk split; exercises the successive-merge loop."""
        params = dict(min_npix=8, min_delta=0.3, min_value=1.4)
        ref = Dendrogram.compute(cube_data, **params)
        res = _simulate_parallel(cube_data, n_chunks=4, **params)
        _assert_dendrograms_equal(ref, res)


# ---------------------------------------------------------------------------
# compute_parallel  (requires mpi4py and a multi-rank environment)
# ---------------------------------------------------------------------------

# The Python package is present, but the MPI runtime library may not be installed.
# Wrap the actual MPI attribute access in a try/except so the tests are skipped
# (not failed) in environments where only the Python package is available.
try:
    from mpi4py import MPI as _MPI_check
    _mpi_runtime_available = True
except RuntimeError:
    _mpi_runtime_available = False

mpi_runtime = pytest.mark.skipif(
    not _mpi_runtime_available,
    reason="MPI runtime library (libmpi.so) not available",
)


class TestComputeParallel:
    """Smoke-tests for the ``compute_parallel`` entry point."""

    @mpi_runtime
    def test_single_rank_matches_serial(self):
        """With a single MPI rank compute_parallel should match the serial result."""
        from ..mpi_dendrogram import compute_parallel
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_size() != 1:
            pytest.skip("Test requires exactly 1 MPI rank")
        data = np.zeros((8, 6))
        data[2, 2] = 5.0
        data[6, 4] = 4.0
        params = dict(min_value=0.5, min_delta=0.5)
        ref = Dendrogram.compute(data, **params)
        res = compute_parallel(data, **params)
        _assert_dendrograms_equal(ref, res)

    def test_raises_on_missing_mpi4py(self, monkeypatch):
        """
        If mpi4py cannot be imported, ``compute_parallel`` must raise
        ``ImportError`` with a helpful message.
        """
        import sys
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "mpi4py":
                raise ImportError("mocked absence of mpi4py")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        # Also remove from sys.modules so the mock is exercised
        monkeypatch.delitem(sys.modules, "mpi4py", raising=False)
        monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)

        from ..mpi_dendrogram import compute_parallel

        with pytest.raises(ImportError, match="mpi4py"):
            compute_parallel(np.zeros((4, 4)))
