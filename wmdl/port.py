"""The only object through which a learning agent touches a world."""


class AgentPort:
    __slots__ = ("_c", "spec", "calls")

    def __init__(self, conn):
        self._c = conn; self.calls = 0; self.spec = self._ask("spec")

    def _ask(self, name, *a):
        self._c.send((name, a, {})); ok, v = self._c.recv()
        if not ok: raise PermissionError(v)
        return v

    def reset(self): return self._ask("reset")
    def step(self, action): self.calls += 1; return self._ask("step", [float(x) for x in action])
    def observe(self, m): self.calls += m; return self._ask("observe", int(m))
    def intervene(self, var, value, m): self.calls += m; return self._ask("intervene", int(var), float(value), int(m))
    def query(self, x): self.calls += 1; return self._ask("query", [int(v) for v in x])
