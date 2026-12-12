"""The descriptions of modules, tasks and sockets, and the text `spu.help` prints from them."""

import streampu as spu


def scaler():
    m = spu.Stateless()
    m.name = "Scaler"
    m.doc = "Multiplies a signal by 2."
    t = m.create_task("scale", doc="y = 2 * x")
    m.create_socket_in(t, "x", 8, spu.float32, doc="signal to scale")
    m.create_socket_out(t, "y", 8, spu.float32, doc="scaled signal\nsame size as x")
    m.create_socket_fwd(t, "gain", 1, spu.float32)
    m.create_codelet(t, lambda mdl, tsk, frame: 0)
    return m


def test_docs_are_empty_by_default():
    src = spu.source_random(8, dtype=spu.int64)
    assert src.doc == "" and src.generate.doc == "" and src.generate.out_data.doc == ""


def test_docs_are_read_and_written():
    m = scaler()
    assert m.doc == "Multiplies a signal by 2."
    assert m.scale.doc == "y = 2 * x"
    assert m.scale.x.doc == "signal to scale" and m.scale.gain.doc == ""
    m.doc, m.scale.doc, m.scale.gain.doc = "new", "new task", "gain applied"
    assert (m.doc, m.scale.doc, m.scale.gain.doc) == ("new", "new task", "gain applied")


def test_help_of_a_module(capsys):
    spu.help(scaler())
    assert capsys.readouterr().out == (
        "Module Scaler  (Module, n_frames = 1)\n"
        "  Multiplies a signal by 2.\n"
        "\n"
        "  scale  (replicable)\n"
        "    y = 2 * x\n"
        "    direction  socket  type        description\n"
        "    in         x       float32[8]  signal to scale\n"
        "    out        y       float32[8]  scaled signal\n"
        "                                   same size as x\n"
        "    fwd        gain    float32[1]\n"
        "\n"
    )


def test_help_of_a_task_and_of_a_socket(capsys):
    m = scaler()
    spu.help(m.scale)
    spu.help(m.scale.x)
    assert capsys.readouterr().out == (
        "Task Scaler.scale  (replicable)\n"
        "  y = 2 * x\n"
        "  direction  socket  type        description\n"
        "  in         x       float32[8]  signal to scale\n"
        "  out        y       float32[8]  scaled signal\n"
        "                                 same size as x\n"
        "  fwd        gain    float32[1]\n"
        "\n"
        "Socket Scaler.scale::x  (in, float32[8])\n"
        "  signal to scale\n"
        "\n"
    )


def test_help_without_docs(capsys):
    spu.help(spu.source_random(8, dtype=spu.int64))
    assert capsys.readouterr().out == (
        "Module Source_random  (n_frames = 1)\n"
        "\n"
        "  generate  (replicable)\n"
        "    direction  socket     type\n"
        "    out        out_data   int64[8]\n"
        "    out        out_count  uint32[1]\n"
        "\n"
    )


def test_verbose_help_shows_the_status_socket_and_the_addresses(capsys):
    spu.help(scaler(), verbose=True)
    out = capsys.readouterr().out
    assert "short name = " in out and "address = 0x" in out
    assert "    out        status  int32[1]    (databytes = 4" in out


def test_docs_follow_the_clones():
    """The copies made for the threads of a sequence keep the descriptions."""
    c = scaler().clone()
    assert c.doc == "Multiplies a signal by 2."
    assert c.scale.doc == "y = 2 * x" and c.scale.x.doc == "signal to scale" and c.scale.y.doc.startswith("scaled")
