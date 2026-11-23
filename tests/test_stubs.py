"""Tests for type-stub post-processing."""

import ast
import subprocess
import sys
from pathlib import Path

import streampu


def test_fix_stubs_types_and_imports(tmp_path):
    stubs = tmp_path / "_ext"
    stubs.mkdir()
    core = stubs / "core.pyi"
    core.write_text(
        "class Socket:\n"
        "    def task(self) -> ...: ...\n"
        "    def dtype(self) -> ...: ...\n"
        "    def numpy(self) -> numpy.ndarray: ...\n"
        "    def wave(self) -> numpy.ndarray: ...\n"
        "class Task:\n"
        "    def module(self) -> ...: ...\n"
        "    def __getitem__(self, arg0: typing.Any) -> typing.Any: ...\n"
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "fix_stubs.py"
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True)
    result = core.read_text()
    assert "import numpy\n" in result
    assert "def task(self) -> Task:" in result
    assert "def dtype(self) -> streampu._ext.dtype:" in result
    assert "def module(self) -> Module:" in result
    assert "def __getitem__(self, arg0: str) -> Socket:" in result
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True)
    assert core.read_text() == result


def test_installed_task_and_socket_signatures():
    stub = Path(streampu.__file__).parent / "_ext" / "core.pyi"
    tree = ast.parse(stub.read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for name in ("Module", "Task"):
        call = next(
            node for node in classes[name].body if isinstance(node, ast.FunctionDef) and node.name == "__call__"
        )
        assert ast.unparse(call.args.vararg.annotation) == "SocketLike"
        assert ast.unparse(call.args.kwarg.annotation) == "SocketLike"
    task = classes["Task"]
    getitem = next(node for node in task.body if isinstance(node, ast.FunctionDef) and node.name == "__getitem__")
    assert ast.unparse(getitem.returns) == "Socket"
    socket = classes["Socket"]
    owner = next(node for node in socket.body if isinstance(node, ast.FunctionDef) and node.name == "task")
    assert ast.unparse(owner.returns) == "Task"
