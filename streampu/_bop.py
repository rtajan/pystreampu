# -*- coding: utf-8 -*-
"""
Provides elementwise binary operators (bop).

Elementwise binary operations are such that `z[i] = bop(s_0[i], s_1[i])`.
"""

from enum import Enum, auto

import numpy as np

import streampu._ext
from streampu import _context_manager, array
from streampu._ext import (
    dtype,
    int8,
    int32,
)
from streampu._ext.core import Module, Socket
from streampu._typing import SocketLike


class BType(Enum):
    """Binary operator enum."""

    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    GE = auto()
    GT = auto()
    LE = auto()
    LT = auto()
    EQ = auto()
    NE = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    MIN = auto()
    MAX = auto()

    def __str__(self) -> str:
        """Return string representation of enum items.

        Returns:
            str : Item as string.
        """
        return self.name.lower()


def _best_dtype(x) -> dtype:
    """Find the best StreamPU dtype for a given input.

    Args:
        x (SocketLike): input data

    Returns:
        dtype: best StreamPU dtype for the input data
    """
    if isinstance(x, Socket):
        return x.dtype

    if isinstance(x, np.ndarray):
        out = dtype.of(x.dtype.name)
        if out is None:
            raise TypeError(f"no compatible StreamPU dtype for numpy dtype '{x.dtype}'.")
        return out

    # scalar case : use numpy to find the best type
    out = dtype.of(np.array(x).dtype.name)
    if out is None:
        raise TypeError(f"no compatible StreamPU dtype for scalar of type '{type(x)}'.")
    return out


def _best_common_dtype(dtype0: dtype, dtype1: dtype) -> dtype:
    """Find the best common StreamPU dtype using NumPy promotion rules."""
    promoted = np.result_type(np.dtype(dtype0.name), np.dtype(dtype1.name))
    out = dtype.of(promoted.name)
    if out is None:
        raise TypeError(f"no compatible StreamPU dtype for promoted dtype '{promoted}'.")
    return out


def _bop_factory(
    n_in0: int,
    n_in1: int,
    bop_type: BType,
    input_type: dtype = int8,
    output_type: dtype = int8,
) -> Module:
    """Build a binary operator module.

    Args:
        n_in0 (int): Number of elements of input socket in0
        n_in1 (int): Number of elements of input socket in1
        bop_type (BType): Type of the binary operator
        input_type (dtype): Input data type
        output_type (dtype): Output data type

    Returns:
        out (Module): StreamPU module binary operator

    Raises:
        TypeError: if input_type or output_type are not dtypes
        AttributeError: if no binary operator can be built
    """
    dtype.throw_if_invalid(input_type)
    dtype.throw_if_invalid(output_type)

    name = f"Binaryop_{str(bop_type)}_{input_type.name}_{output_type.name}"

    try:
        return getattr(streampu._ext.bop, name)(n_in0, n_in1)
    except AttributeError as exc:
        ex_msg = f"binary operator '{name}' does not exist."
        raise AttributeError(ex_msg) from exc


def bop(
    bop_type: BType,
    s_0: Socket,
    s_1: SocketLike,
    fwd: bool = False,
    rev: bool = False,
    output_dtype: dtype = None,
) -> Socket:
    """
    Binary operator factory from Sockets.

    Args:
        bop_type (BType): Type of binary operator
        s_0 (Socket): First input of the binary operator (must be a Socket).
        s_1 (SocketLike): Second input of the binary operator.
        fwd (bool): If true, performs operations in place.
        rev (bool): If true, exchange s_0 and s_1 (for right-bops).
        output_dtype(dtype): output data type

    Returns:
        out (Socket): Binary operation elementwise result.
    """
    name = str(bop_type)
    n_frames = s_0.task.module.n_frames
    input_dtype = s_0.dtype

    s_1 = array(s_1, dtype=s_0.dtype)

    if fwd or rev:
        s = s_1
        s_1 = s_0
        s_0 = s

    if not output_dtype:
        output_dtype = input_dtype

    comparisons = ["eq", "ge", "gt", "le", "lt", "ne"]
    if name in comparisons and not output_dtype:
        output_dtype = int32

    n_in0 = s_0.n_elmts // n_frames
    n_in1 = s_1.n_elmts // n_frames
    the_bop = _bop_factory(n_in0, n_in1, bop_type, input_dtype, output_dtype)
    the_bop.n_frames = n_frames

    if fwd:
        _context_manager.store_task(the_bop.performf)
        the_bop.performf(s_0, s_1)
        s_1._mrv = the_bop.performf.fwd
        return s_1

    _context_manager.store_task(the_bop.perform)

    return the_bop.perform(s_0, s_1)


def add(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Add two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype (dtype): dtype of the output socket

    Returns:
        out (Socket): out[i] = s_0[i] + s_1[i]
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.ADD, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def sub(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Substract two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype (dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = s_0[i] - s_1[i]
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.SUB, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def mul(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Multiply two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = s_0[i] * s_1[i]
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.MUL, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def div(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Divide two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = s_0[i] / s_1[i]
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.DIV, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def greater_equal(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (>=).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] >= s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.GE, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def greater(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (>).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] > s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.GT, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def equal(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (==).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] == s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.EQ, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def not_equal(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (!=).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] != s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.NE, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def less_equal(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (<=).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] <= s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.LE, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def less(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compare two sockets componentwise (<).

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out (Socket): z[i] = (s_0[i] < s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.LT, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def bitwise_and(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compute bitwise AND between two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out(Socket): z[i] = (s_0[i] & s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.AND, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def bitwise_or(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compute bitwise OR between two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out(Socket): z[i] = (s_0[i] | s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.OR, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def bitwise_xor(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compute bitwise XOR between two sockets componentwise.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out(Socket): out[i] = (s_0[i] ^ s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.XOR, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def min(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compute componentwise min.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out(Socket): out[i] = min(s_0[i], s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.MIN, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


def max(s_0: SocketLike, s_1: SocketLike, output_dtype: dtype = None) -> Socket:
    """
    Compute componentwise max.

    Args:
        s_0 (SocketLike): sockets to process
        s_1 (SocketLike): sockets to process
        output_dtype(dtype): dtype of the output socket

    Returns:
        out(Socket): out[i] = max(s_0[i], s_1[i])
    """
    common = _best_common_dtype(_best_dtype(s_0), _best_dtype(s_1))
    return bop(BType.MAX, array(s_0, dtype=common), array(s_1, dtype=common), output_dtype=output_dtype or common)


__all__ = [
    "BType",
    "bop",
    "add",
    "sub",
    "mul",
    "div",
    "greater_equal",
    "greater",
    "equal",
    "not_equal",
    "less_equal",
    "less",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "min",
    "max",
]
