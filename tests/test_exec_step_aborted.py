# -*- coding: utf-8 -*-
"""Sequence.exec_step on a frame that a task aborts (ProcessingAborted).

The rest of the frame is skipped, as in exec.
"""

import streampu as spu


class OddDropper(spu.Stateful_core):
    """Copy the input, but abort the frame when its first value is odd."""

    def __init__(self, N, dtype):
        super().__init__()
        tsk = self.create_task("drop")
        self.create_socket_in(tsk, "input", N, dtype)
        self.create_socket_out(tsk, "output", N, dtype)
        self.create_codelet(tsk, OddDropper._drop)

    @staticmethod
    def _drop(mdl, tsk, frame_id):
        if tsk["input"].numpy[0, 0] % 2:
            tsk.abort_processing()
        tsk["output"].numpy[:] = tsk["input"].numpy
        return 0

    def clone(self):
        other = type(self).__new__(type(self))
        spu.Stateful_core.__init__(other)
        return other


class Counter(spu.Stateful_core):
    """A source: 1, 2, 3, ... (one value per frame)."""

    def __init__(self, N, dtype):
        super().__init__()
        self.k = 0
        tsk = self.create_task("count")
        self.create_socket_out(tsk, "output", N, dtype)
        self.create_codelet(tsk, Counter._count)

    @staticmethod
    def _count(mdl, tsk, frame_id):
        mdl.k += 1
        tsk["output"].numpy[:] = mdl.k
        return 0

    def clone(self):
        other = type(self).__new__(type(self))
        spu.Stateful_core.__init__(other)
        other.k = self.k
        return other


def _chain():
    N = 4
    cnt = Counter(N, spu.int32)
    drop = OddDropper(N, spu.int32)
    x = drop.drop(cnt.count(auto_exec=False), auto_exec=False)
    y = x + 1
    return spu.Sequence(y, 1), y


def test_exec_step_skips_an_aborted_frame():
    """The task that aborts is returned, the next step ends the frame, and the next frame starts from the first task."""
    seq, y = _chain()
    names = []
    for _ in range(12):
        t = seq.exec_step()
        names.append(None if t is None else t.name)
    # frame 1 (value 1, odd): count, drop (aborted), end of frame
    # frame 2 (value 2): count, drop, the constant 1, add, end of frame
    assert names[:8] == ["count", "drop", None, "count", "drop", "read", "perform", None]
    assert names[8:11] == ["count", "drop", None]


def test_exec_step_matches_exec():
    """Stepping runs the same frames as exec."""
    seq, y = _chain()
    out = []
    for _ in range(6):
        while (t := seq.exec_step()) is not None:
            if t.name == "perform":
                out.append(int(y.numpy[0, 0]))
    assert out == [3, 5, 7]
