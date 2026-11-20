"""Codelets compiled by numba and Python codelets executed by the threads of a Sequence."""

import numpy as np
import pytest

import streampu as spu

N = 64


def _scale_module(codelet):
    mdl = spu.Stateless()
    task = mdl.create_task("scale")
    mdl.create_socket_in(task, "x", N, spu.float32)
    mdl.create_socket_out(task, "y", N, spu.float32)
    mdl.create_codelet(task, codelet)
    return mdl


def test_numba_codelet():
    numba = pytest.importorskip("numba")

    @numba.njit(nogil=True, fastmath=True)
    def scale(x, y):
        for f in range(x.shape[0]):
            for i in range(x.shape[1]):
                y[f, i] = 2 * x[f, i]
        return 0

    mdl = _scale_module(scale)
    y = mdl.scale(spu.array(np.arange(N, dtype=np.float32)))
    np.testing.assert_array_equal(y.numpy[0], 2 * np.arange(N, dtype=np.float32))


def test_numba_codelet_with_extra_args():
    numba = pytest.importorskip("numba")

    @numba.njit(nogil=True)
    def scale(gain, x, y):
        for f in range(x.shape[0]):
            for i in range(x.shape[1]):
                y[f, i] = gain * x[f, i]
        return 0

    mdl = _scale_module(spu.numba_codelet(scale, extra_args=lambda m: (np.float32(3.0),)))
    y = mdl.scale(spu.array(np.arange(N, dtype=np.float32)))
    np.testing.assert_array_equal(y.numpy[0], 3 * np.arange(N, dtype=np.float32))


@pytest.mark.parametrize("n_threads", [1, 4])
def test_python_codelet_in_threads(n_threads):
    def scale(module, task, frame_id):
        task["y"].numpy[:] = 2 * task["x"].numpy
        return 0

    mdl = _scale_module(scale)
    x = spu.array(np.arange(N, dtype=np.float32))
    y = mdl.scale(x)
    seq = spu.Sequence(y, n_threads)
    seq.exec_n_times(100)
    np.testing.assert_array_equal(y.numpy[0], 2 * np.arange(N, dtype=np.float32))
