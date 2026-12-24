"""
Discharging of CEK machine values into terms, as done by the reference implementation
(dischargeCekValue): the environment of closures is substituted into their bodies.
"""

from ..ast import *


def discharge(value: AST) -> AST:
    """Turns a value returned by the machine into a term without environments"""
    if isinstance(value, BoundStateLambda):
        env = {k: v for k, v in value.state.items() if k != value.var_name}
        return Lambda(value.var_name, _discharge_term(value.term, env))
    if isinstance(value, BoundStateDelay):
        return Delay(_discharge_term(value.term, dict(value.state)))
    if isinstance(value, ForcedBuiltIn):
        res = BuiltIn(value.builtin)
        for _ in range(value.applied_forces):
            res = Force(res)
        for arg in value.bound_arguments:
            res = Apply(res, discharge(arg))
        return res
    if isinstance(value, Constr):
        return Constr(value.tag, [discharge(f) for f in value.fields])
    assert isinstance(value, Constant), f"Unexpected value {value}"
    return value


def _discharge_term(term: AST, env: dict) -> AST:
    if isinstance(term, Variable):
        return discharge(env[term.name]) if term.name in env else term
    if isinstance(term, BoundStateLambda):
        assert not term.state, "Unexpected closure inside a term"
        inner_env = {k: v for k, v in env.items() if k != term.var_name}
        return Lambda(term.var_name, _discharge_term(term.term, inner_env))
    if isinstance(term, BoundStateDelay):
        assert not term.state, "Unexpected closure inside a term"
        return Delay(_discharge_term(term.term, env))
    if isinstance(term, Force):
        return Force(_discharge_term(term.term, env))
    if isinstance(term, Apply):
        return Apply(_discharge_term(term.f, env), _discharge_term(term.x, env))
    if isinstance(term, Constr):
        return Constr(term.tag, [_discharge_term(f, env) for f in term.fields])
    if isinstance(term, Case):
        return Case(
            _discharge_term(term.scrutinee, env),
            [_discharge_term(b, env) for b in term.branches],
        )
    return term
