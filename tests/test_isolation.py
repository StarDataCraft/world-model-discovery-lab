"""The agent must not be able to reach hidden world rules."""
import ast, os
import numpy as np, pytest
from wmdl.worlds import open_world

ROOT = os.path.join(os.path.dirname(__file__), "..", "wmdl")


def test_agent_code_never_imports_worlds_or_evaluator():
    for f in [os.path.join(ROOT, "port.py")] + [os.path.join(ROOT, "agent", x) for x in os.listdir(os.path.join(ROOT, "agent")) if x.endswith(".py")]:
        for n in ast.walk(ast.parse(open(f).read())):
            names = [a.name for a in n.names] + [getattr(n, "module", "") or ""] if isinstance(n, (ast.Import, ast.ImportFrom)) else []
            assert not any("worlds" in m or "evalkit" in m or "oracle" in m for m in names), (f, names)


@pytest.mark.parametrize("kind", ["physics", "ecology", "causal", "rules"])
def test_agent_pipe_refuses_evaluator_calls(kind):
    port, ev = open_world(kind, 1)
    for name in ("truth", "ctx", "shift", "true_state", "test_do", "__dict__", "p", "W"):
        with pytest.raises(PermissionError): port._ask(name)
    assert ev.truth(); ev.close()


def test_agent_reset_cannot_choose_state():
    port, ev = open_world("physics", 1)
    port._c.send(("reset", ([.9, .9, 0, 0],), {})); assert port._c.recv()[0] is False; ev.close()


def test_spec_contains_no_parameters():
    port, ev = open_world("physics", 3); truth = [v for v in ev.truth().values() if isinstance(v, float)]
    assert not any(isinstance(v, float) and any(abs(v - t) < 1e-9 for t in truth) for v in port.spec.values()); assert not hasattr(port, "world"); ev.close()


def test_two_worlds_with_same_interface_look_identical_before_acting():
    a, ea = open_world("physics", 1); b, eb = open_world("physics", 2); assert a.spec == b.spec; assert ea.truth() != eb.truth(); ea.close(); eb.close()


def test_untouchable_variable():
    port, ev = open_world("causal", 4, untouchable=1); bad = ev.truth()["fixed"][0]
    with pytest.raises(PermissionError): port.intervene(bad, 1.0, 1)
    ev.close()
