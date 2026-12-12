# Core classes

These classes are implemented in C++ and exposed with pybind11. Their methods are those
of the corresponding [StreamPU](https://aff3ct.github.io/streampu) classes, plus a few
Python methods added by `streampu` (calling a task, operators on sockets…).

## Socket

::: streampu._ext.core.Socket

## Task

::: streampu._ext.core.Task

## Module

::: streampu._ext.core.Module

## Data types

::: streampu._ext.dtype

## Tools

### help

```python
spu.help(obj, verbose=False)
```

Print the tasks and sockets of a module (`obj` is a `Module`), the sockets of a task
(`obj` is a `Task`) or the description of a socket (`obj` is a `Socket`): for each, its
description (`doc`, when given), then the direction, type and number of elements per
frame of each socket. With `verbose=True`, it also prints the `status` socket of each
task and the addresses.

```python
>>> spu.help(mdl)
Module Scaler  (Module, n_frames = 1)
  Multiplies a signal by 2.

  scale  (replicable)
    y = 2 * x
    direction  socket  type        description
    in         x       float32[8]  signal to scale
    out        y       float32[8]  scaled signal
```

::: streampu._ext.Signal_handler

::: streampu._ext.FormatFlags

### Exceptions

The exceptions raised by StreamPU, see [Debugging and stopping](../guides/debugging.md#errors).

::: streampu._ext.exceptions
