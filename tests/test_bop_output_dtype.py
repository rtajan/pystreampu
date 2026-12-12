"""Binary operators with an explicit output dtype: the inputs keep their common dtype."""

import numpy as np
import pytest

import streampu as spu

X = np.array([[-1e-5, 2e-5, 0.5, 2.5, -2.5, 1.7]], dtype=np.float32)
Y = np.array([[0.0, 0.0, 0.7, 2.5, -2.0, 0.2]], dtype=np.float32)

CASES = [
    (spu.greater, np.greater),
    (spu.greater_equal, np.greater_equal),
    (spu.less, np.less),
    (spu.less_equal, np.less_equal),
    (spu.equal, np.equal),
    (spu.not_equal, np.not_equal),
    (spu.min, np.minimum),
    (spu.max, np.maximum),
    (spu.add, np.add),
    (spu.sub, np.subtract),
    (spu.mul, np.multiply),
    (spu.div, np.divide),
]


@pytest.mark.parametrize("spu_op, np_op", CASES, ids=[c[0].__name__ for c in CASES])
def test_inputs_are_not_cast_to_the_output_dtype(spu_op, np_op):
    """The operation runs on the inputs, then its result is converted, as in numpy."""
    x, y = spu.array(X), spu.array(Y)
    out = spu_op(x, y, output_dtype=spu.int32)
    assert out.dtype.name == "int32"
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np_op(X, Y)
    keep = np.isfinite(expected)  # x / 0: the conversion to int32 is not defined
    np.testing.assert_array_equal(out.numpy[keep], expected[keep].astype(np.int32))


def test_greater_than_zero_with_small_values():
    """Values smaller than 1 are not truncated before the comparison."""
    out = spu.greater(spu.array(X), 0.0, output_dtype=spu.int32)
    np.testing.assert_array_equal(out.numpy, [[0, 1, 1, 1, 0, 1]])
