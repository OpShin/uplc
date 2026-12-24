import unittest

import cbor2
from pathlib import Path

from parameterized import parameterized

from uplc import *
from uplc import compiler_config
from uplc.transformer import unique_variables
from uplc.optimizer import pre_evaluation, remove_force_delay
from uplc.lexer import strip_comments
from uplc.ast import *

SAMPLE_CONTRACT = p = Program(
    version=(1, 0, 0),
    term=Apply(
        Apply(
            Apply(
                Lambda(
                    var_name="p0",
                    term=Lambda(
                        var_name="p1",
                        term=Lambda(
                            var_name="p2",
                            term=Force(
                                term=Apply(
                                    f=Apply(
                                        f=Apply(
                                            f=Force(
                                                term=BuiltIn(
                                                    builtin=BuiltInFun.IfThenElse,
                                                    applied_forces=0,
                                                    bound_arguments=[],
                                                )
                                            ),
                                            x=Apply(
                                                f=Lambda(
                                                    var_name="s",
                                                    term=Apply(
                                                        f=Lambda(
                                                            var_name="g",
                                                            term=Apply(
                                                                f=Apply(
                                                                    f=Apply(
                                                                        f=Apply(
                                                                            f=Apply(
                                                                                f=Variable(
                                                                                    name="g"
                                                                                ),
                                                                                x=Variable(
                                                                                    name="g"
                                                                                ),
                                                                            ),
                                                                            x=Apply(
                                                                                f=BuiltIn(
                                                                                    builtin=BuiltInFun.UnIData,
                                                                                    applied_forces=0,
                                                                                    bound_arguments=[],
                                                                                ),
                                                                                x=Variable(
                                                                                    name="p0"
                                                                                ),
                                                                            ),
                                                                        ),
                                                                        x=Apply(
                                                                            f=BuiltIn(
                                                                                builtin=BuiltInFun.UnIData,
                                                                                applied_forces=0,
                                                                                bound_arguments=[],
                                                                            ),
                                                                            x=Variable(
                                                                                name="p1"
                                                                            ),
                                                                        ),
                                                                    ),
                                                                    x=Variable(
                                                                        name="p2"
                                                                    ),
                                                                ),
                                                                x=Variable(name="s"),
                                                            ),
                                                            state=frozendict.frozendict(
                                                                {}
                                                            ),
                                                        ),
                                                        x=Force(
                                                            term=Apply(
                                                                f=Apply(
                                                                    f=Apply(
                                                                        f=Lambda(
                                                                            var_name="s",
                                                                            term=Apply(
                                                                                f=Lambda(
                                                                                    var_name="s",
                                                                                    term=Lambda(
                                                                                        var_name="x",
                                                                                        term=Lambda(
                                                                                            var_name="def",
                                                                                            term=Force(
                                                                                                term=Apply(
                                                                                                    f=Apply(
                                                                                                        f=Apply(
                                                                                                            f=Force(
                                                                                                                term=BuiltIn(
                                                                                                                    builtin=BuiltInFun.IfThenElse,
                                                                                                                    applied_forces=0,
                                                                                                                    bound_arguments=[],
                                                                                                                )
                                                                                                            ),
                                                                                                            x=Apply(
                                                                                                                f=Apply(
                                                                                                                    f=BuiltIn(
                                                                                                                        builtin=BuiltInFun.EqualsByteString,
                                                                                                                        applied_forces=0,
                                                                                                                        bound_arguments=[],
                                                                                                                    ),
                                                                                                                    x=Variable(
                                                                                                                        name="x"
                                                                                                                    ),
                                                                                                                ),
                                                                                                                x=BuiltinByteString(
                                                                                                                    value=b"validator"
                                                                                                                ),
                                                                                                            ),
                                                                                                        ),
                                                                                                        x=Delay(
                                                                                                            term=Delay(
                                                                                                                term=Lambda(
                                                                                                                    var_name="f",
                                                                                                                    term=Lambda(
                                                                                                                        var_name="p0",
                                                                                                                        term=Lambda(
                                                                                                                            var_name="p1",
                                                                                                                            term=Lambda(
                                                                                                                                var_name="p2",
                                                                                                                                term=Lambda(
                                                                                                                                    var_name="s",
                                                                                                                                    term=Apply(
                                                                                                                                        f=Lambda(
                                                                                                                                            var_name="s",
                                                                                                                                            term=Apply(
                                                                                                                                                f=Apply(
                                                                                                                                                    f=BuiltIn(
                                                                                                                                                        builtin=BuiltInFun.EqualsInteger,
                                                                                                                                                        applied_forces=0,
                                                                                                                                                        bound_arguments=[],
                                                                                                                                                    ),
                                                                                                                                                    x=Apply(
                                                                                                                                                        f=Lambda(
                                                                                                                                                            var_name="s",
                                                                                                                                                            term=Apply(
                                                                                                                                                                f=Apply(
                                                                                                                                                                    f=BuiltIn(
                                                                                                                                                                        builtin=BuiltInFun.AddInteger,
                                                                                                                                                                        applied_forces=0,
                                                                                                                                                                        bound_arguments=[],
                                                                                                                                                                    ),
                                                                                                                                                                    x=Apply(
                                                                                                                                                                        f=Lambda(
                                                                                                                                                                            var_name="s",
                                                                                                                                                                            term=Force(
                                                                                                                                                                                term=Apply(
                                                                                                                                                                                    f=Apply(
                                                                                                                                                                                        f=Variable(
                                                                                                                                                                                            name="s"
                                                                                                                                                                                        ),
                                                                                                                                                                                        x=BuiltinByteString(
                                                                                                                                                                                            value=b"datum"
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                    x=Delay(
                                                                                                                                                                                        term=Apply(
                                                                                                                                                                                            f=Lambda(
                                                                                                                                                                                                var_name="_",
                                                                                                                                                                                                term=Error(),
                                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                                    {}
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                            x=Apply(
                                                                                                                                                                                                f=Apply(
                                                                                                                                                                                                    f=Force(
                                                                                                                                                                                                        term=BuiltIn(
                                                                                                                                                                                                            builtin=BuiltInFun.Trace,
                                                                                                                                                                                                            applied_forces=0,
                                                                                                                                                                                                            bound_arguments=[],
                                                                                                                                                                                                        )
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    x=BuiltinString(
                                                                                                                                                                                                        value="NameError"
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                                x=BuiltinUnit(),
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                            {}
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                )
                                                                                                                                                                            ),
                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                {}
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                        x=Variable(
                                                                                                                                                                            name="s"
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                                x=Apply(
                                                                                                                                                                    f=Lambda(
                                                                                                                                                                        var_name="s",
                                                                                                                                                                        term=Force(
                                                                                                                                                                            term=Apply(
                                                                                                                                                                                f=Apply(
                                                                                                                                                                                    f=Variable(
                                                                                                                                                                                        name="s"
                                                                                                                                                                                    ),
                                                                                                                                                                                    x=BuiltinByteString(
                                                                                                                                                                                        value=b"redeemer"
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                                x=Delay(
                                                                                                                                                                                    term=Apply(
                                                                                                                                                                                        f=Lambda(
                                                                                                                                                                                            var_name="_",
                                                                                                                                                                                            term=Error(),
                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                {}
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                        x=Apply(
                                                                                                                                                                                            f=Apply(
                                                                                                                                                                                                f=Force(
                                                                                                                                                                                                    term=BuiltIn(
                                                                                                                                                                                                        builtin=BuiltInFun.Trace,
                                                                                                                                                                                                        applied_forces=0,
                                                                                                                                                                                                        bound_arguments=[],
                                                                                                                                                                                                    )
                                                                                                                                                                                                ),
                                                                                                                                                                                                x=BuiltinString(
                                                                                                                                                                                                    value="NameError"
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                            x=BuiltinUnit(),
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                        {}
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                            )
                                                                                                                                                                        ),
                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                            {}
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                    x=Variable(
                                                                                                                                                                        name="s"
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                            ),
                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                {}
                                                                                                                                                            ),
                                                                                                                                                        ),
                                                                                                                                                        x=Variable(
                                                                                                                                                            name="s"
                                                                                                                                                        ),
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                                x=Apply(
                                                                                                                                                    f=Lambda(
                                                                                                                                                        var_name="s",
                                                                                                                                                        term=BuiltinInteger(
                                                                                                                                                            value=42
                                                                                                                                                        ),
                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                            {}
                                                                                                                                                        ),
                                                                                                                                                    ),
                                                                                                                                                    x=Variable(
                                                                                                                                                        name="s"
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                {}
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                        x=Apply(
                                                                                                                                            f=Lambda(
                                                                                                                                                var_name="s",
                                                                                                                                                term=Variable(
                                                                                                                                                    name="s"
                                                                                                                                                ),
                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                    {}
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                            x=Lambda(
                                                                                                                                                var_name="x",
                                                                                                                                                term=Lambda(
                                                                                                                                                    var_name="def",
                                                                                                                                                    term=Force(
                                                                                                                                                        term=Apply(
                                                                                                                                                            f=Apply(
                                                                                                                                                                f=Apply(
                                                                                                                                                                    f=Force(
                                                                                                                                                                        term=BuiltIn(
                                                                                                                                                                            builtin=BuiltInFun.IfThenElse,
                                                                                                                                                                            applied_forces=0,
                                                                                                                                                                            bound_arguments=[],
                                                                                                                                                                        )
                                                                                                                                                                    ),
                                                                                                                                                                    x=Apply(
                                                                                                                                                                        f=Apply(
                                                                                                                                                                            f=BuiltIn(
                                                                                                                                                                                builtin=BuiltInFun.EqualsByteString,
                                                                                                                                                                                applied_forces=0,
                                                                                                                                                                                bound_arguments=[],
                                                                                                                                                                            ),
                                                                                                                                                                            x=Variable(
                                                                                                                                                                                name="x"
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                        x=BuiltinByteString(
                                                                                                                                                                            value=b"context"
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                                x=Delay(
                                                                                                                                                                    term=Delay(
                                                                                                                                                                        term=Variable(
                                                                                                                                                                            name="p2"
                                                                                                                                                                        ),
                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                            {}
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                        {}
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                            ),
                                                                                                                                                            x=Delay(
                                                                                                                                                                term=Force(
                                                                                                                                                                    term=Apply(
                                                                                                                                                                        f=Apply(
                                                                                                                                                                            f=Apply(
                                                                                                                                                                                f=Force(
                                                                                                                                                                                    term=BuiltIn(
                                                                                                                                                                                        builtin=BuiltInFun.IfThenElse,
                                                                                                                                                                                        applied_forces=0,
                                                                                                                                                                                        bound_arguments=[],
                                                                                                                                                                                    )
                                                                                                                                                                                ),
                                                                                                                                                                                x=Apply(
                                                                                                                                                                                    f=Apply(
                                                                                                                                                                                        f=BuiltIn(
                                                                                                                                                                                            builtin=BuiltInFun.EqualsByteString,
                                                                                                                                                                                            applied_forces=0,
                                                                                                                                                                                            bound_arguments=[],
                                                                                                                                                                                        ),
                                                                                                                                                                                        x=Variable(
                                                                                                                                                                                            name="x"
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                    x=BuiltinByteString(
                                                                                                                                                                                        value=b"redeemer"
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                            ),
                                                                                                                                                                            x=Delay(
                                                                                                                                                                                term=Delay(
                                                                                                                                                                                    term=Variable(
                                                                                                                                                                                        name="p1"
                                                                                                                                                                                    ),
                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                        {}
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                    {}
                                                                                                                                                                                ),
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                        x=Delay(
                                                                                                                                                                            term=Force(
                                                                                                                                                                                term=Apply(
                                                                                                                                                                                    f=Apply(
                                                                                                                                                                                        f=Apply(
                                                                                                                                                                                            f=Force(
                                                                                                                                                                                                term=BuiltIn(
                                                                                                                                                                                                    builtin=BuiltInFun.IfThenElse,
                                                                                                                                                                                                    applied_forces=0,
                                                                                                                                                                                                    bound_arguments=[],
                                                                                                                                                                                                )
                                                                                                                                                                                            ),
                                                                                                                                                                                            x=Apply(
                                                                                                                                                                                                f=Apply(
                                                                                                                                                                                                    f=BuiltIn(
                                                                                                                                                                                                        builtin=BuiltInFun.EqualsByteString,
                                                                                                                                                                                                        applied_forces=0,
                                                                                                                                                                                                        bound_arguments=[],
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    x=Variable(
                                                                                                                                                                                                        name="x"
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                                x=BuiltinByteString(
                                                                                                                                                                                                    value=b"datum"
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                        x=Delay(
                                                                                                                                                                                            term=Delay(
                                                                                                                                                                                                term=Variable(
                                                                                                                                                                                                    name="p0"
                                                                                                                                                                                                ),
                                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                                    {}
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                {}
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                    x=Delay(
                                                                                                                                                                                        term=Force(
                                                                                                                                                                                            term=Apply(
                                                                                                                                                                                                f=Apply(
                                                                                                                                                                                                    f=Apply(
                                                                                                                                                                                                        f=Force(
                                                                                                                                                                                                            term=BuiltIn(
                                                                                                                                                                                                                builtin=BuiltInFun.IfThenElse,
                                                                                                                                                                                                                applied_forces=0,
                                                                                                                                                                                                                bound_arguments=[],
                                                                                                                                                                                                            )
                                                                                                                                                                                                        ),
                                                                                                                                                                                                        x=Apply(
                                                                                                                                                                                                            f=Apply(
                                                                                                                                                                                                                f=BuiltIn(
                                                                                                                                                                                                                    builtin=BuiltInFun.EqualsByteString,
                                                                                                                                                                                                                    applied_forces=0,
                                                                                                                                                                                                                    bound_arguments=[],
                                                                                                                                                                                                                ),
                                                                                                                                                                                                                x=Variable(
                                                                                                                                                                                                                    name="x"
                                                                                                                                                                                                                ),
                                                                                                                                                                                                            ),
                                                                                                                                                                                                            x=BuiltinByteString(
                                                                                                                                                                                                                value=b"validator"
                                                                                                                                                                                                            ),
                                                                                                                                                                                                        ),
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    x=Delay(
                                                                                                                                                                                                        term=Delay(
                                                                                                                                                                                                            term=Variable(
                                                                                                                                                                                                                name="f"
                                                                                                                                                                                                            ),
                                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                                {}
                                                                                                                                                                                                            ),
                                                                                                                                                                                                        ),
                                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                                            {}
                                                                                                                                                                                                        ),
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                                x=Delay(
                                                                                                                                                                                                    term=Apply(
                                                                                                                                                                                                        f=Apply(
                                                                                                                                                                                                            f=Variable(
                                                                                                                                                                                                                name="s"
                                                                                                                                                                                                            ),
                                                                                                                                                                                                            x=Variable(
                                                                                                                                                                                                                name="x"
                                                                                                                                                                                                            ),
                                                                                                                                                                                                        ),
                                                                                                                                                                                                        x=Variable(
                                                                                                                                                                                                            name="def"
                                                                                                                                                                                                        ),
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                                        {}
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                            )
                                                                                                                                                                                        ),
                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                            {}
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                )
                                                                                                                                                                            ),
                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                {}
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                    )
                                                                                                                                                                ),
                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                    {}
                                                                                                                                                                ),
                                                                                                                                                            ),
                                                                                                                                                        )
                                                                                                                                                    ),
                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                        {}
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                    {}
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                    ),
                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                        {}
                                                                                                                                    ),
                                                                                                                                ),
                                                                                                                                state=frozendict.frozendict(
                                                                                                                                    {}
                                                                                                                                ),
                                                                                                                            ),
                                                                                                                            state=frozendict.frozendict(
                                                                                                                                {}
                                                                                                                            ),
                                                                                                                        ),
                                                                                                                        state=frozendict.frozendict(
                                                                                                                            {}
                                                                                                                        ),
                                                                                                                    ),
                                                                                                                    state=frozendict.frozendict(
                                                                                                                        {}
                                                                                                                    ),
                                                                                                                ),
                                                                                                                state=frozendict.frozendict(
                                                                                                                    {}
                                                                                                                ),
                                                                                                            ),
                                                                                                            state=frozendict.frozendict(
                                                                                                                {}
                                                                                                            ),
                                                                                                        ),
                                                                                                    ),
                                                                                                    x=Delay(
                                                                                                        term=Apply(
                                                                                                            f=Apply(
                                                                                                                f=Variable(
                                                                                                                    name="s"
                                                                                                                ),
                                                                                                                x=Variable(
                                                                                                                    name="x"
                                                                                                                ),
                                                                                                            ),
                                                                                                            x=Variable(
                                                                                                                name="def"
                                                                                                            ),
                                                                                                        ),
                                                                                                        state=frozendict.frozendict(
                                                                                                            {}
                                                                                                        ),
                                                                                                    ),
                                                                                                )
                                                                                            ),
                                                                                            state=frozendict.frozendict(
                                                                                                {}
                                                                                            ),
                                                                                        ),
                                                                                        state=frozendict.frozendict(
                                                                                            {}
                                                                                        ),
                                                                                    ),
                                                                                    state=frozendict.frozendict(
                                                                                        {}
                                                                                    ),
                                                                                ),
                                                                                x=Apply(
                                                                                    f=Lambda(
                                                                                        var_name="s",
                                                                                        term=Variable(
                                                                                            name="s"
                                                                                        ),
                                                                                        state=frozendict.frozendict(
                                                                                            {}
                                                                                        ),
                                                                                    ),
                                                                                    x=Apply(
                                                                                        f=Lambda(
                                                                                            var_name="s",
                                                                                            term=Variable(
                                                                                                name="s"
                                                                                            ),
                                                                                            state=frozendict.frozendict(
                                                                                                {}
                                                                                            ),
                                                                                        ),
                                                                                        x=Apply(
                                                                                            f=Lambda(
                                                                                                var_name="s",
                                                                                                term=Variable(
                                                                                                    name="s"
                                                                                                ),
                                                                                                state=frozendict.frozendict(
                                                                                                    {}
                                                                                                ),
                                                                                            ),
                                                                                            x=Apply(
                                                                                                f=Lambda(
                                                                                                    var_name="s",
                                                                                                    term=Variable(
                                                                                                        name="s"
                                                                                                    ),
                                                                                                    state=frozendict.frozendict(
                                                                                                        {}
                                                                                                    ),
                                                                                                ),
                                                                                                x=Apply(
                                                                                                    f=Lambda(
                                                                                                        var_name="s",
                                                                                                        term=Variable(
                                                                                                            name="s"
                                                                                                        ),
                                                                                                        state=frozendict.frozendict(
                                                                                                            {}
                                                                                                        ),
                                                                                                    ),
                                                                                                    x=Apply(
                                                                                                        f=Lambda(
                                                                                                            var_name="s",
                                                                                                            term=Variable(
                                                                                                                name="s"
                                                                                                            ),
                                                                                                            state=frozendict.frozendict(
                                                                                                                {}
                                                                                                            ),
                                                                                                        ),
                                                                                                        x=Apply(
                                                                                                            f=Lambda(
                                                                                                                var_name="s",
                                                                                                                term=Variable(
                                                                                                                    name="s"
                                                                                                                ),
                                                                                                                state=frozendict.frozendict(
                                                                                                                    {}
                                                                                                                ),
                                                                                                            ),
                                                                                                            x=Apply(
                                                                                                                f=Lambda(
                                                                                                                    var_name="s",
                                                                                                                    term=Variable(
                                                                                                                        name="s"
                                                                                                                    ),
                                                                                                                    state=frozendict.frozendict(
                                                                                                                        {}
                                                                                                                    ),
                                                                                                                ),
                                                                                                                x=Apply(
                                                                                                                    f=Lambda(
                                                                                                                        var_name="s",
                                                                                                                        term=Variable(
                                                                                                                            name="s"
                                                                                                                        ),
                                                                                                                        state=frozendict.frozendict(
                                                                                                                            {}
                                                                                                                        ),
                                                                                                                    ),
                                                                                                                    x=Apply(
                                                                                                                        f=Lambda(
                                                                                                                            var_name="s",
                                                                                                                            term=Variable(
                                                                                                                                name="s"
                                                                                                                            ),
                                                                                                                            state=frozendict.frozendict(
                                                                                                                                {}
                                                                                                                            ),
                                                                                                                        ),
                                                                                                                        x=Apply(
                                                                                                                            f=Lambda(
                                                                                                                                var_name="s",
                                                                                                                                term=Variable(
                                                                                                                                    name="s"
                                                                                                                                ),
                                                                                                                                state=frozendict.frozendict(
                                                                                                                                    {}
                                                                                                                                ),
                                                                                                                            ),
                                                                                                                            x=Apply(
                                                                                                                                f=Lambda(
                                                                                                                                    var_name="s",
                                                                                                                                    term=Variable(
                                                                                                                                        name="s"
                                                                                                                                    ),
                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                        {}
                                                                                                                                    ),
                                                                                                                                ),
                                                                                                                                x=Apply(
                                                                                                                                    f=Lambda(
                                                                                                                                        var_name="s",
                                                                                                                                        term=Variable(
                                                                                                                                            name="s"
                                                                                                                                        ),
                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                            {}
                                                                                                                                        ),
                                                                                                                                    ),
                                                                                                                                    x=Apply(
                                                                                                                                        f=Lambda(
                                                                                                                                            var_name="s",
                                                                                                                                            term=Variable(
                                                                                                                                                name="s"
                                                                                                                                            ),
                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                {}
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                        x=Apply(
                                                                                                                                            f=Lambda(
                                                                                                                                                var_name="s",
                                                                                                                                                term=Variable(
                                                                                                                                                    name="s"
                                                                                                                                                ),
                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                    {}
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                            x=Apply(
                                                                                                                                                f=Lambda(
                                                                                                                                                    var_name="s",
                                                                                                                                                    term=Variable(
                                                                                                                                                        name="s"
                                                                                                                                                    ),
                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                        {}
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                                x=Apply(
                                                                                                                                                    f=Lambda(
                                                                                                                                                        var_name="s",
                                                                                                                                                        term=Variable(
                                                                                                                                                            name="s"
                                                                                                                                                        ),
                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                            {}
                                                                                                                                                        ),
                                                                                                                                                    ),
                                                                                                                                                    x=Apply(
                                                                                                                                                        f=Lambda(
                                                                                                                                                            var_name="s",
                                                                                                                                                            term=Variable(
                                                                                                                                                                name="s"
                                                                                                                                                            ),
                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                {}
                                                                                                                                                            ),
                                                                                                                                                        ),
                                                                                                                                                        x=Apply(
                                                                                                                                                            f=Lambda(
                                                                                                                                                                var_name="s",
                                                                                                                                                                term=Variable(
                                                                                                                                                                    name="s"
                                                                                                                                                                ),
                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                    {}
                                                                                                                                                                ),
                                                                                                                                                            ),
                                                                                                                                                            x=Apply(
                                                                                                                                                                f=Lambda(
                                                                                                                                                                    var_name="s",
                                                                                                                                                                    term=Variable(
                                                                                                                                                                        name="s"
                                                                                                                                                                    ),
                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                        {}
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                                x=Apply(
                                                                                                                                                                    f=Lambda(
                                                                                                                                                                        var_name="s",
                                                                                                                                                                        term=Variable(
                                                                                                                                                                            name="s"
                                                                                                                                                                        ),
                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                            {}
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                    x=Apply(
                                                                                                                                                                        f=Lambda(
                                                                                                                                                                            var_name="s",
                                                                                                                                                                            term=Variable(
                                                                                                                                                                                name="s"
                                                                                                                                                                            ),
                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                {}
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                        x=Apply(
                                                                                                                                                                            f=Lambda(
                                                                                                                                                                                var_name="s",
                                                                                                                                                                                term=Variable(
                                                                                                                                                                                    name="s"
                                                                                                                                                                                ),
                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                    {}
                                                                                                                                                                                ),
                                                                                                                                                                            ),
                                                                                                                                                                            x=Apply(
                                                                                                                                                                                f=Lambda(
                                                                                                                                                                                    var_name="s",
                                                                                                                                                                                    term=Variable(
                                                                                                                                                                                        name="s"
                                                                                                                                                                                    ),
                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                        {}
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                                x=Apply(
                                                                                                                                                                                    f=Lambda(
                                                                                                                                                                                        var_name="s",
                                                                                                                                                                                        term=Variable(
                                                                                                                                                                                            name="s"
                                                                                                                                                                                        ),
                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                            {}
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                    x=Apply(
                                                                                                                                                                                        f=Lambda(
                                                                                                                                                                                            var_name="s",
                                                                                                                                                                                            term=Variable(
                                                                                                                                                                                                name="s"
                                                                                                                                                                                            ),
                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                {}
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                        x=Apply(
                                                                                                                                                                                            f=Lambda(
                                                                                                                                                                                                var_name="s",
                                                                                                                                                                                                term=Variable(
                                                                                                                                                                                                    name="s"
                                                                                                                                                                                                ),
                                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                                    {}
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                            x=Apply(
                                                                                                                                                                                                f=Lambda(
                                                                                                                                                                                                    var_name="s",
                                                                                                                                                                                                    term=Variable(
                                                                                                                                                                                                        name="s"
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                                        {}
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                                x=Apply(
                                                                                                                                                                                                    f=Lambda(
                                                                                                                                                                                                        var_name="s",
                                                                                                                                                                                                        term=Variable(
                                                                                                                                                                                                            name="s"
                                                                                                                                                                                                        ),
                                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                                            {}
                                                                                                                                                                                                        ),
                                                                                                                                                                                                    ),
                                                                                                                                                                                                    x=Apply(
                                                                                                                                                                                                        f=Lambda(
                                                                                                                                                                                                            var_name="s",
                                                                                                                                                                                                            term=Variable(
                                                                                                                                                                                                                name="s"
                                                                                                                                                                                                            ),
                                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                                {}
                                                                                                                                                                                                            ),
                                                                                                                                                                                                        ),
                                                                                                                                                                                                        x=Apply(
                                                                                                                                                                                                            f=Lambda(
                                                                                                                                                                                                                var_name="s",
                                                                                                                                                                                                                term=Variable(
                                                                                                                                                                                                                    name="s"
                                                                                                                                                                                                                ),
                                                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                                                    {}
                                                                                                                                                                                                                ),
                                                                                                                                                                                                            ),
                                                                                                                                                                                                            x=Apply(
                                                                                                                                                                                                                f=Lambda(
                                                                                                                                                                                                                    var_name="s",
                                                                                                                                                                                                                    term=Variable(
                                                                                                                                                                                                                        name="s"
                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                                                        {}
                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                ),
                                                                                                                                                                                                                x=Apply(
                                                                                                                                                                                                                    f=Lambda(
                                                                                                                                                                                                                        var_name="s",
                                                                                                                                                                                                                        term=Variable(
                                                                                                                                                                                                                            name="s"
                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                                                            {}
                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                    x=Apply(
                                                                                                                                                                                                                        f=Lambda(
                                                                                                                                                                                                                            var_name="s",
                                                                                                                                                                                                                            term=Variable(
                                                                                                                                                                                                                                name="s"
                                                                                                                                                                                                                            ),
                                                                                                                                                                                                                            state=frozendict.frozendict(
                                                                                                                                                                                                                                {}
                                                                                                                                                                                                                            ),
                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                        x=Apply(
                                                                                                                                                                                                                            f=Lambda(
                                                                                                                                                                                                                                var_name="s",
                                                                                                                                                                                                                                term=Variable(
                                                                                                                                                                                                                                    name="s"
                                                                                                                                                                                                                                ),
                                                                                                                                                                                                                                state=frozendict.frozendict(
                                                                                                                                                                                                                                    {}
                                                                                                                                                                                                                                ),
                                                                                                                                                                                                                            ),
                                                                                                                                                                                                                            x=Apply(
                                                                                                                                                                                                                                f=Lambda(
                                                                                                                                                                                                                                    var_name="s",
                                                                                                                                                                                                                                    term=Variable(
                                                                                                                                                                                                                                        name="s"
                                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                                                                                                                        {}
                                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                                ),
                                                                                                                                                                                                                                x=Apply(
                                                                                                                                                                                                                                    f=Lambda(
                                                                                                                                                                                                                                        var_name="s",
                                                                                                                                                                                                                                        term=Variable(
                                                                                                                                                                                                                                            name="s"
                                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                                                                                                                            {}
                                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                                    x=Variable(
                                                                                                                                                                                                                                        name="s"
                                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                                ),
                                                                                                                                                                                                                            ),
                                                                                                                                                                                                                        ),
                                                                                                                                                                                                                    ),
                                                                                                                                                                                                                ),
                                                                                                                                                                                                            ),
                                                                                                                                                                                                        ),
                                                                                                                                                                                                    ),
                                                                                                                                                                                                ),
                                                                                                                                                                                            ),
                                                                                                                                                                                        ),
                                                                                                                                                                                    ),
                                                                                                                                                                                ),
                                                                                                                                                                            ),
                                                                                                                                                                        ),
                                                                                                                                                                    ),
                                                                                                                                                                ),
                                                                                                                                                            ),
                                                                                                                                                        ),
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                    ),
                                                                                                                                ),
                                                                                                                            ),
                                                                                                                        ),
                                                                                                                    ),
                                                                                                                ),
                                                                                                            ),
                                                                                                        ),
                                                                                                    ),
                                                                                                ),
                                                                                            ),
                                                                                        ),
                                                                                    ),
                                                                                ),
                                                                            ),
                                                                            state=frozendict.frozendict(
                                                                                {}
                                                                            ),
                                                                        ),
                                                                        x=Variable(
                                                                            name="s"
                                                                        ),
                                                                    ),
                                                                    x=BuiltinByteString(
                                                                        value=b"validator"
                                                                    ),
                                                                ),
                                                                x=Delay(
                                                                    term=Apply(
                                                                        f=Lambda(
                                                                            var_name="_",
                                                                            term=Error(),
                                                                            state=frozendict.frozendict(
                                                                                {}
                                                                            ),
                                                                        ),
                                                                        x=Apply(
                                                                            f=Apply(
                                                                                f=Force(
                                                                                    term=BuiltIn(
                                                                                        builtin=BuiltInFun.Trace,
                                                                                        applied_forces=0,
                                                                                        bound_arguments=[],
                                                                                    )
                                                                                ),
                                                                                x=BuiltinString(
                                                                                    value="NameError"
                                                                                ),
                                                                            ),
                                                                            x=BuiltinUnit(),
                                                                        ),
                                                                    ),
                                                                    state=frozendict.frozendict(
                                                                        {}
                                                                    ),
                                                                ),
                                                            )
                                                        ),
                                                    ),
                                                    state=frozendict.frozendict({}),
                                                ),
                                                x=Lambda(
                                                    var_name="x",
                                                    term=Lambda(
                                                        var_name="def",
                                                        term=Force(
                                                            term=Apply(
                                                                f=Apply(
                                                                    f=Apply(
                                                                        f=Force(
                                                                            term=BuiltIn(
                                                                                builtin=BuiltInFun.IfThenElse,
                                                                                applied_forces=0,
                                                                                bound_arguments=[],
                                                                            )
                                                                        ),
                                                                        x=Apply(
                                                                            f=Apply(
                                                                                f=BuiltIn(
                                                                                    builtin=BuiltInFun.EqualsByteString,
                                                                                    applied_forces=0,
                                                                                    bound_arguments=[],
                                                                                ),
                                                                                x=Variable(
                                                                                    name="x"
                                                                                ),
                                                                            ),
                                                                            x=BuiltinByteString(
                                                                                value=b"range"
                                                                            ),
                                                                        ),
                                                                    ),
                                                                    x=Delay(
                                                                        term=Delay(
                                                                            term=Lambda(
                                                                                var_name="f",
                                                                                term=Lambda(
                                                                                    var_name="limit",
                                                                                    term=Lambda(
                                                                                        var_name="s",
                                                                                        term=Apply(
                                                                                            f=Apply(
                                                                                                f=Apply(
                                                                                                    f=Lambda(
                                                                                                        var_name="limit",
                                                                                                        term=Lambda(
                                                                                                            var_name="step",
                                                                                                            term=Apply(
                                                                                                                f=Lambda(
                                                                                                                    var_name="g",
                                                                                                                    term=Apply(
                                                                                                                        f=Variable(
                                                                                                                            name="g"
                                                                                                                        ),
                                                                                                                        x=Variable(
                                                                                                                            name="g"
                                                                                                                        ),
                                                                                                                    ),
                                                                                                                    state=frozendict.frozendict(
                                                                                                                        {}
                                                                                                                    ),
                                                                                                                ),
                                                                                                                x=Lambda(
                                                                                                                    var_name="f",
                                                                                                                    term=Lambda(
                                                                                                                        var_name="cur",
                                                                                                                        term=Force(
                                                                                                                            term=Apply(
                                                                                                                                f=Apply(
                                                                                                                                    f=Apply(
                                                                                                                                        f=Force(
                                                                                                                                            term=BuiltIn(
                                                                                                                                                builtin=BuiltInFun.IfThenElse,
                                                                                                                                                applied_forces=0,
                                                                                                                                                bound_arguments=[],
                                                                                                                                            )
                                                                                                                                        ),
                                                                                                                                        x=Apply(
                                                                                                                                            f=Apply(
                                                                                                                                                f=BuiltIn(
                                                                                                                                                    builtin=BuiltInFun.LessThanInteger,
                                                                                                                                                    applied_forces=0,
                                                                                                                                                    bound_arguments=[],
                                                                                                                                                ),
                                                                                                                                                x=Variable(
                                                                                                                                                    name="cur"
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                            x=Variable(
                                                                                                                                                name="limit"
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                    ),
                                                                                                                                    x=Delay(
                                                                                                                                        term=Apply(
                                                                                                                                            f=Apply(
                                                                                                                                                f=Force(
                                                                                                                                                    term=BuiltIn(
                                                                                                                                                        builtin=BuiltInFun.MkCons,
                                                                                                                                                        applied_forces=0,
                                                                                                                                                        bound_arguments=[],
                                                                                                                                                    )
                                                                                                                                                ),
                                                                                                                                                x=Variable(
                                                                                                                                                    name="cur"
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                            x=Apply(
                                                                                                                                                f=Apply(
                                                                                                                                                    f=Variable(
                                                                                                                                                        name="f"
                                                                                                                                                    ),
                                                                                                                                                    x=Variable(
                                                                                                                                                        name="f"
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                                x=Apply(
                                                                                                                                                    f=Apply(
                                                                                                                                                        f=BuiltIn(
                                                                                                                                                            builtin=BuiltInFun.AddInteger,
                                                                                                                                                            applied_forces=0,
                                                                                                                                                            bound_arguments=[],
                                                                                                                                                        ),
                                                                                                                                                        x=Variable(
                                                                                                                                                            name="cur"
                                                                                                                                                        ),
                                                                                                                                                    ),
                                                                                                                                                    x=Variable(
                                                                                                                                                        name="step"
                                                                                                                                                    ),
                                                                                                                                                ),
                                                                                                                                            ),
                                                                                                                                        ),
                                                                                                                                        state=frozendict.frozendict(
                                                                                                                                            {}
                                                                                                                                        ),
                                                                                                                                    ),
                                                                                                                                ),
                                                                                                                                x=Delay(
                                                                                                                                    term=Apply(
                                                                                                                                        f=BuiltIn(
                                                                                                                                            builtin=BuiltInFun.MkNilData,
                                                                                                                                            applied_forces=0,
                                                                                                                                            bound_arguments=[],
                                                                                                                                        ),
                                                                                                                                        x=BuiltinUnit(),
                                                                                                                                    ),
                                                                                                                                    state=frozendict.frozendict(
                                                                                                                                        {}
                                                                                                                                    ),
                                                                                                                                ),
                                                                                                                            )
                                                                                                                        ),
                                                                                                                        state=frozendict.frozendict(
                                                                                                                            {}
                                                                                                                        ),
                                                                                                                    ),
                                                                                                                    state=frozendict.frozendict(
                                                                                                                        {}
                                                                                                                    ),
                                                                                                                ),
                                                                                                            ),
                                                                                                            state=frozendict.frozendict(
                                                                                                                {}
                                                                                                            ),
                                                                                                        ),
                                                                                                        state=frozendict.frozendict(
                                                                                                            {}
                                                                                                        ),
                                                                                                    ),
                                                                                                    x=Variable(
                                                                                                        name="limit"
                                                                                                    ),
                                                                                                ),
                                                                                                x=BuiltinInteger(
                                                                                                    value=1
                                                                                                ),
                                                                                            ),
                                                                                            x=BuiltinInteger(
                                                                                                value=0
                                                                                            ),
                                                                                        ),
                                                                                        state=frozendict.frozendict(
                                                                                            {}
                                                                                        ),
                                                                                    ),
                                                                                    state=frozendict.frozendict(
                                                                                        {}
                                                                                    ),
                                                                                ),
                                                                                state=frozendict.frozendict(
                                                                                    {}
                                                                                ),
                                                                            ),
                                                                            state=frozendict.frozendict(
                                                                                {}
                                                                            ),
                                                                        ),
                                                                        state=frozendict.frozendict(
                                                                            {}
                                                                        ),
                                                                    ),
                                                                ),
                                                                x=Delay(
                                                                    term=Force(
                                                                        term=Apply(
                                                                            f=Apply(
                                                                                f=Apply(
                                                                                    f=Force(
                                                                                        term=BuiltIn(
                                                                                            builtin=BuiltInFun.IfThenElse,
                                                                                            applied_forces=0,
                                                                                            bound_arguments=[],
                                                                                        )
                                                                                    ),
                                                                                    x=Apply(
                                                                                        f=Apply(
                                                                                            f=BuiltIn(
                                                                                                builtin=BuiltInFun.EqualsByteString,
                                                                                                applied_forces=0,
                                                                                                bound_arguments=[],
                                                                                            ),
                                                                                            x=Variable(
                                                                                                name="x"
                                                                                            ),
                                                                                        ),
                                                                                        x=BuiltinByteString(
                                                                                            value=b"print"
                                                                                        ),
                                                                                    ),
                                                                                ),
                                                                                x=Delay(
                                                                                    term=Delay(
                                                                                        term=Lambda(
                                                                                            var_name="f",
                                                                                            term=Lambda(
                                                                                                var_name="x",
                                                                                                term=Lambda(
                                                                                                    var_name="s",
                                                                                                    term=Apply(
                                                                                                        f=Apply(
                                                                                                            f=Force(
                                                                                                                term=BuiltIn(
                                                                                                                    builtin=BuiltInFun.Trace,
                                                                                                                    applied_forces=0,
                                                                                                                    bound_arguments=[],
                                                                                                                )
                                                                                                            ),
                                                                                                            x=Variable(
                                                                                                                name="x"
                                                                                                            ),
                                                                                                        ),
                                                                                                        x=Apply(
                                                                                                            f=Apply(
                                                                                                                f=BuiltIn(
                                                                                                                    builtin=BuiltInFun.ConstrData,
                                                                                                                    applied_forces=0,
                                                                                                                    bound_arguments=[],
                                                                                                                ),
                                                                                                                x=BuiltinInteger(
                                                                                                                    value=0
                                                                                                                ),
                                                                                                            ),
                                                                                                            x=Apply(
                                                                                                                f=BuiltIn(
                                                                                                                    builtin=BuiltInFun.MkNilData,
                                                                                                                    applied_forces=0,
                                                                                                                    bound_arguments=[],
                                                                                                                ),
                                                                                                                x=BuiltinUnit(),
                                                                                                            ),
                                                                                                        ),
                                                                                                    ),
                                                                                                    state=frozendict.frozendict(
                                                                                                        {}
                                                                                                    ),
                                                                                                ),
                                                                                                state=frozendict.frozendict(
                                                                                                    {}
                                                                                                ),
                                                                                            ),
                                                                                            state=frozendict.frozendict(
                                                                                                {}
                                                                                            ),
                                                                                        ),
                                                                                        state=frozendict.frozendict(
                                                                                            {}
                                                                                        ),
                                                                                    ),
                                                                                    state=frozendict.frozendict(
                                                                                        {}
                                                                                    ),
                                                                                ),
                                                                            ),
                                                                            x=Delay(
                                                                                term=Apply(
                                                                                    f=Apply(
                                                                                        f=Lambda(
                                                                                            var_name="x",
                                                                                            term=Lambda(
                                                                                                var_name="def",
                                                                                                term=Variable(
                                                                                                    name="def"
                                                                                                ),
                                                                                                state=frozendict.frozendict(
                                                                                                    {}
                                                                                                ),
                                                                                            ),
                                                                                            state=frozendict.frozendict(
                                                                                                {}
                                                                                            ),
                                                                                        ),
                                                                                        x=Variable(
                                                                                            name="x"
                                                                                        ),
                                                                                    ),
                                                                                    x=Variable(
                                                                                        name="def"
                                                                                    ),
                                                                                ),
                                                                                state=frozendict.frozendict(
                                                                                    {}
                                                                                ),
                                                                            ),
                                                                        )
                                                                    ),
                                                                    state=frozendict.frozendict(
                                                                        {}
                                                                    ),
                                                                ),
                                                            )
                                                        ),
                                                        state=frozendict.frozendict({}),
                                                    ),
                                                    state=frozendict.frozendict({}),
                                                ),
                                            ),
                                        ),
                                        x=Delay(
                                            term=BuiltinUnit(),
                                            state=frozendict.frozendict({}),
                                        ),
                                    ),
                                    x=Delay(
                                        term=Apply(
                                            f=Lambda(
                                                var_name="_",
                                                term=Error(),
                                                state=frozendict.frozendict({}),
                                            ),
                                            x=Apply(
                                                f=Apply(
                                                    f=Force(
                                                        term=BuiltIn(
                                                            builtin=BuiltInFun.Trace,
                                                            applied_forces=0,
                                                            bound_arguments=[],
                                                        )
                                                    ),
                                                    x=BuiltinString(
                                                        value="ValidationError"
                                                    ),
                                                ),
                                                x=BuiltinUnit(),
                                            ),
                                        ),
                                        state=frozendict.frozendict({}),
                                    ),
                                )
                            ),
                            state=frozendict.frozendict({}),
                        ),
                        state=frozendict.frozendict({}),
                    ),
                    state=frozendict.frozendict({}),
                ),
                PlutusInteger(20),
            ),
            PlutusInteger(22),
        ),
        BuiltinUnit(),
    ),
)


class MiscTest(unittest.TestCase):
    def test_simple_contract(self):
        p = SAMPLE_CONTRACT
        # should not raise
        d = dumps(p)
        # should not raise
        parse(d)
        # should not raise
        r = eval(p)
        self.assertEqual(r.result, BuiltinUnit())

    def test_unpack_plutus_data(self):
        p = Program(
            (1, 0, 0),
            Apply(
                BuiltIn(BuiltInFun.UnConstrData),
                data_from_cbor(
                    bytes.fromhex(
                        "d8799fd8799fd8799fd8799f581ce3a0254c00994f731550f81239f12a60c9fd3ce9b9b191543152ec22ffd8799fd8799fd8799f581cb1bec305ddc80189dac8b628ee0adfbe5245c53b84e678ed7ec23d75ffffffff581ce3a0254c00994f731550f81239f12a60c9fd3ce9b9b191543152ec221b0000018bcfe56800d8799fd8799f4040ffd8799f581cdda5fdb1002f7389b33e036b6afee82a8189becb6cba852e8b79b4fb480014df1047454e53ffffffd8799fd87a801a00989680ffff"
                    )
                ),
            ),
        )
        # should not raise anything
        d = dumps(p)
        # should not raise anything
        parse(d)
        r = eval(p)
        # should not raise anything
        r.result.dumps()
        self.assertEqual(
            r.result,
            BuiltinPair(
                l_value=BuiltinInteger(value=0),
                r_value=BuiltinList(
                    values=[
                        PlutusConstr(
                            constructor=0,
                            fields=[
                                PlutusConstr(
                                    constructor=0,
                                    fields=[
                                        PlutusConstr(
                                            constructor=0,
                                            fields=[
                                                PlutusByteString(
                                                    value=b'\xe3\xa0%L\x00\x99Os\x15P\xf8\x129\xf1*`\xc9\xfd<\xe9\xb9\xb1\x91T1R\xec"'
                                                )
                                            ],
                                        ),
                                        PlutusConstr(
                                            constructor=0,
                                            fields=[
                                                PlutusConstr(
                                                    constructor=0,
                                                    fields=[
                                                        PlutusConstr(
                                                            constructor=0,
                                                            fields=[
                                                                PlutusByteString(
                                                                    value=b"\xb1\xbe\xc3\x05\xdd\xc8\x01\x89\xda\xc8\xb6(\xee\n\xdf\xbeRE\xc5;\x84\xe6x\xed~\xc2=u"
                                                                )
                                                            ],
                                                        )
                                                    ],
                                                )
                                            ],
                                        ),
                                    ],
                                ),
                                PlutusByteString(
                                    value=b'\xe3\xa0%L\x00\x99Os\x15P\xf8\x129\xf1*`\xc9\xfd<\xe9\xb9\xb1\x91T1R\xec"'
                                ),
                                PlutusInteger(value=1700000000000),
                                PlutusConstr(
                                    constructor=0,
                                    fields=[
                                        PlutusConstr(
                                            constructor=0,
                                            fields=[
                                                PlutusByteString(value=b""),
                                                PlutusByteString(value=b""),
                                            ],
                                        ),
                                        PlutusConstr(
                                            constructor=0,
                                            fields=[
                                                PlutusByteString(
                                                    value=b"\xdd\xa5\xfd\xb1\x00/s\x89\xb3>\x03kj\xfe\xe8*\x81\x89\xbe\xcbl\xba\x85.\x8by\xb4\xfb"
                                                ),
                                                PlutusByteString(
                                                    value=b"\x00\x14\xdf\x10GENS"
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        PlutusConstr(
                            constructor=0,
                            fields=[
                                PlutusConstr(constructor=1, fields=[]),
                                PlutusInteger(value=10000000),
                            ],
                        ),
                    ]
                ),
            ),
        )

    def test_parse(self):
        p = parse(
            """
(program
  1.0.0
  [ [ [ (force (delay [(lam i_0 (con integer 2)) (con bytestring #02)])) (builtin addInteger) ] (error) ] (con pair<list<integer>,unit> [[],()]) ]
)
        """
        )
        print(dumps(p))

    @parameterized.expand(
        [
            """(con (pair (pair (list integer) bytestring) data) (([1], #01), Constr 1 [I 2, B #00, List [I 1, I 2], Map [(I 1, B #01)]]))""",
            """(con data (Map []))""",
            """(con (list data) [I 0, B #])""",
            """(con (pair data data) (I 0, B #))""",
        ]
    )
    def test_parse_constants(self, program):
        program = f"(program 1.0.0 {program})"
        p = parse(program)
        self.assertEqual(dumps(p, UPLCDialect.Plutus), program)

    @parameterized.expand(
        [
            """(con (pair (pair (list integer) bytestring) data) (([1], #01), (Constr 1 [I 2, B #00, List [I 1, I 2], Map [(I 1, B #01)]])))""",
            """(con (list data) [(I 0), (B #)])""",
            """(con (pair data data) ((I 0), (B #)))""",
        ]
    )
    @unittest.expectedFailure
    def test_reject_constants(self, program):
        program = f"(program 1.0.0 {program})"
        p = parse(program)

    def test_simple_contract_rewrite(self):
        p = SAMPLE_CONTRACT
        # should not raise
        p = unique_variables.UniqueVariableTransformer().visit(p)
        # should not raise
        d = dumps(p)
        # should not raise
        parse(d)
        r = eval(p)
        self.assertEqual(r.result, BuiltinUnit())

    @parameterized.expand(
        [
            (
                "-- here is a comment \n and here is normal text",
                "\n and here is normal text",
            ),
            ("-- here is a comment ", ""),
        ]
    )
    def test_strip_comments(self, input, expected):
        self.assertEqual(strip_comments(input), expected)

    @parameterized.expand(
        [
            ("""(program 1.0.0 (con data 123)""",),
            ("""(program 1.0.0 (con data { ByteString #00})""",),
        ]
    )
    def test_parse_fail(self, i):
        try:
            parse(i)
            self.fail("Unexpextedly passed")
        except SyntaxError:
            pass

    def test_simple_contract_optimize(self):
        p = SAMPLE_CONTRACT
        # should not raise
        p = pre_evaluation.PreEvaluationOptimizer().visit(p)
        # should not raise
        d = dumps(p)
        # should not raise
        parse(d)
        r = eval(p)
        self.assertEqual(r.result, BuiltinUnit())

    def test_log_single(self):
        x = "Hello, world!"
        p = Program(
            (1, 0, 0),
            Apply(
                Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=x)),
                BuiltinUnit(),
            ),
        )
        r = eval(p)
        self.assertIn(x, r.logs, "Trace did not produce a log.")
        self.assertEqual(
            r.result, BuiltinUnit(), "Trace did not return second argument"
        )

    def test_log_double(self):
        x = "Hello, world!"
        y = "Hello, world 2!"
        p = Program(
            (1, 0, 0),
            Apply(
                Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=y)),
                Apply(
                    Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=x)),
                    BuiltinUnit(),
                ),
            ),
        )
        r = eval(p)
        self.assertIn(x, r.logs, "Trace did not produce a log for first message.")
        self.assertIn(y, r.logs, "Trace did not produce a log for second message.")
        self.assertEqual(r.logs, [x, y], "Trace did log in correct order.")
        self.assertEqual(
            r.result, BuiltinUnit(), "Trace did not return second argument"
        )

    def test_trace_removal_preeval(self):
        x = "Hello, world!"
        y = "Hello, world 2!"
        p = Program(
            (1, 0, 0),
            Apply(
                Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=y)),
                Apply(
                    Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=x)),
                    BuiltinUnit(),
                ),
            ),
        )
        p = pre_evaluation.PreEvaluationOptimizer(skip_traces=False).visit(p)
        r = eval(p)
        self.assertNotIn(
            x, r.logs, "Trace was produced even though rewrite should have removed it"
        )
        self.assertNotIn(y, r.logs, "Trace did not produce a log for second message.")
        self.assertEqual(r.logs, [], "Trace did log.")
        self.assertEqual(
            r.result, BuiltinUnit(), "Trace did not return second argument"
        )

    def test_no_trace_removal_preeval(self):
        x = "Hello, world!"
        y = "Hello, world 2!"
        p = Program(
            (1, 0, 0),
            Apply(
                Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=y)),
                Apply(
                    Apply(Force(BuiltIn(BuiltInFun.Trace)), BuiltinString(value=x)),
                    BuiltinUnit(),
                ),
            ),
        )
        p = pre_evaluation.PreEvaluationOptimizer(skip_traces=True).visit(p)
        r = eval(p)
        self.assertIn(x, r.logs, "Trace did not produce a log for first message.")
        self.assertIn(y, r.logs, "Trace did not produce a log for second message.")
        self.assertEqual(r.logs, [x, y], "Trace did log in correct order.")
        self.assertEqual(
            r.result, BuiltinUnit(), "Trace did not return second argument"
        )

    def test_force_delay_removal(self):
        p = Program((1, 0, 0), Force(Delay(Error())))
        p = remove_force_delay.ForceDelayRemover().visit(p)
        self.assertEqual(p.term, Error(), "Force-Delay was not removed.")

    def test_inline_variables_single_use_guaranteed(self):
        """Variable used once in a guaranteed position is inlined."""
        from uplc.optimizer.inline_variables import InlineVariableOptimizer
        from uplc.transformer.unique_variables import UniqueVariableTransformer

        # [(lam x [addInteger x (con integer 1)]) (con integer 10)]
        p = Program(
            (1, 0, 0),
            Apply(
                Lambda(
                    "x",
                    Apply(
                        Apply(BuiltIn(BuiltInFun.AddInteger), Variable("x")),
                        BuiltinInteger(1),
                    ),
                ),
                BuiltinInteger(10),
            ),
        )
        p = UniqueVariableTransformer().visit(p)
        p_inlined = InlineVariableOptimizer().visit(p)
        # The Lambda binding should have been removed (outer Apply(Lambda, val) is gone)
        self.assertNotIsInstance(
            p_inlined.term.f,
            Lambda,
            "Variable was not inlined - Lambda binding should be gone",
        )
        # Result must still be correct
        r = eval(p_inlined)
        self.assertEqual(r.result, BuiltinInteger(11))

    def test_inline_variables_not_inlined_when_used_twice(self):
        """Variable used twice is NOT inlined."""
        from uplc.optimizer.inline_variables import InlineVariableOptimizer
        from uplc.transformer.unique_variables import UniqueVariableTransformer

        # [(lam x [x x]) (con integer 5)]
        p = Program(
            (1, 0, 0),
            Apply(
                Lambda("x", Apply(Variable("x"), Variable("x"))),
                BuiltinInteger(5),
            ),
        )
        p = UniqueVariableTransformer().visit(p)
        before = p.dumps()
        p_after = InlineVariableOptimizer().visit(p)
        self.assertEqual(
            before, p_after.dumps(), "Double-use variable should NOT be inlined"
        )

    def test_inline_variables_not_inlined_inside_delay(self):
        """Variable used inside Delay is NOT inlined (not guaranteed)."""
        from uplc.optimizer.inline_variables import InlineVariableOptimizer
        from uplc.transformer.unique_variables import UniqueVariableTransformer

        # [(lam x (delay x)) (con integer 42)]
        p = Program(
            (1, 0, 0),
            Apply(
                Lambda("x", Delay(Variable("x"))),
                BuiltinInteger(42),
            ),
        )
        p = UniqueVariableTransformer().visit(p)
        before = p.dumps()
        p_after = InlineVariableOptimizer().visit(p)
        self.assertEqual(
            before, p_after.dumps(), "Variable inside Delay should NOT be inlined"
        )

    def test_inline_variables_not_inlined_inside_lambda(self):
        """Variable used only inside a nested Lambda body is NOT inlined."""
        from uplc.optimizer.inline_variables import InlineVariableOptimizer
        from uplc.transformer.unique_variables import UniqueVariableTransformer

        # [(lam x (lam y x)) (con integer 5)]
        p = Program(
            (1, 0, 0),
            Apply(
                Lambda("x", Lambda("y", Variable("x"))),
                BuiltinInteger(5),
            ),
        )
        p = UniqueVariableTransformer().visit(p)
        before = p.dumps()
        p_after = InlineVariableOptimizer().visit(p)
        self.assertEqual(
            before, p_after.dumps(), "Variable inside Lambda body should NOT be inlined"
        )

    def test_inline_variables_o3_preserves_semantics(self):
        """O3 compilation with inline_variables produces the same results as O0."""
        with open("examples/fibonacci.uplc", "r") as f:
            p = parse(f.read())
        p0 = tools.compile(p, compiler_config.OPT_O0_CONFIG)
        p3 = tools.compile(p, compiler_config.OPT_O3_CONFIG)
        for i in range(5):
            r0 = eval(p0, BuiltinInteger(i))
            r3 = eval(p3, BuiltinInteger(i))
            self.assertEqual(
                r0.result,
                r3.result,
                f"O3 result differs from O0 for input {i}",
            )

    def test_inline_variables_case_scrutinee_guaranteed(self):
        """Variable in Case scrutinee position is inlined (guaranteed)."""
        from uplc.optimizer.inline_variables import (
            GuaranteedExecutionChecker,
            VariableOccurrenceCounter,
        )

        # body = (case x (lam y y))  -- x is in scrutinee, guaranteed
        body = Case(Variable("x"), [Lambda("y", Variable("y"))])
        counter = VariableOccurrenceCounter()
        counter.visit(body)
        self.assertEqual(counter.counts.get("x", 0), 1)
        self.assertTrue(
            GuaranteedExecutionChecker("x").visit(body),
            "x in Case scrutinee should be in guaranteed position",
        )

    def test_inline_variables_case_branch_not_guaranteed(self):
        """Variable inside Case branch is NOT in a guaranteed position."""
        from uplc.optimizer.inline_variables import GuaranteedExecutionChecker

        # body = (case (con integer 0) (lam y x))  -- x is only in branch, not scrutinee
        body = Case(BuiltinInteger(0), [Lambda("y", Variable("x"))])
        self.assertFalse(
            GuaranteedExecutionChecker("x").visit(body),
            "x inside Case branch should NOT be in guaranteed position",
        )

    def test_inline_variables_constr_field_guaranteed(self):
        """Variable inside a Constr field is in a guaranteed position."""
        from uplc.optimizer.inline_variables import (
            GuaranteedExecutionChecker,
            InlineVariableOptimizer,
        )
        from uplc.transformer.unique_variables import UniqueVariableTransformer

        # GuaranteedExecutionChecker: x inside Constr fields should be guaranteed
        body = Constr(0, [Variable("x"), BuiltinInteger(1)])
        self.assertTrue(
            GuaranteedExecutionChecker("x").visit(body),
            "x inside Constr fields should be in guaranteed position",
        )

        # Also verify the optimizer actually inlines through a Constr field
        # [(lam x (constr 0 x (con integer 1))) (con integer 5)]
        p = Program(
            (1, 0, 0),
            Apply(
                Lambda("x", Constr(0, [Variable("x"), BuiltinInteger(1)])),
                BuiltinInteger(5),
            ),
        )
        p = UniqueVariableTransformer().visit(p)
        p_inlined = InlineVariableOptimizer().visit(p)
        # After inlining, Apply(Lambda, val) is replaced by the Constr directly
        self.assertIsInstance(
            p_inlined.term,
            Constr,
            "Variable in Constr field was not inlined - Apply(Lambda,...) should become Constr directly",
        )

    def test_inline_variables_program_visit(self):
        """GuaranteedExecutionChecker.visit_Program delegates to the term."""
        from uplc.optimizer.inline_variables import GuaranteedExecutionChecker

        # Program wrapping a body where x is in a guaranteed position
        prog = Program((1, 0, 0), Variable("x"))
        self.assertTrue(
            GuaranteedExecutionChecker("x").visit(prog),
            "x at top-level of Program should be in guaranteed position",
        )

        # Program wrapping a body where x is NOT guaranteed (inside Delay)
        prog_not_guaranteed = Program((1, 0, 0), Delay(Variable("x")))
        self.assertFalse(
            GuaranteedExecutionChecker("x").visit(prog_not_guaranteed),
            "x inside Delay in Program should NOT be in guaranteed position",
        )

    def test_compiler_options(self):
        with open("examples/fibonacci.uplc", "r") as f:
            p = parse(f.read())
        p1 = tools.compile(p, compiler_config.OPT_O0_CONFIG)
        p2 = tools.compile(p, compiler_config.OPT_O3_CONFIG)
        self.assertNotEqual(
            p1.dumps(), p2.dumps(), "Compiler options did not change the program."
        )
        for i in range(5):
            r1 = eval(p1, BuiltinInteger(i))
            r2 = eval(p2, BuiltinInteger(i))
            self.assertEqual(
                r1.result,
                r2.result,
                "Compiler options did not produce the same result.",
            )

    def test_append_plutusdata_list(self):
        with open(Path(__file__).parent / "constr.uplc", "r") as f:
            program = f.read()
        p = parse(program)
        r = eval(p)
        self.assertEqual(
            r.result,
            PlutusConstr(0, []),
        )

    def test_case_constr_encoding(self):
        with open(Path(__file__).parent / "case_constr" / "case_constr.uplc", "r") as f:
            program = f.read()
        p = parse(program)
        encoded = flatten(p)
        with open(Path(__file__).parent / "case_constr" / "case_constr.flat", "r") as f:
            encoded_ref = bytes.fromhex(f.read())
        self.assertEqual(encoded, encoded_ref)
        decoded = unflatten(encoded_ref)
        self.assertEqual(p, decoded)

    def test_invalid_json_combination(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"bytes": 2}'
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected bytes in 'bytes'", str(context.exception).lower())

    def test_invalid_json_combination_2(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"int": "0F"}'
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected integer in 'int'", str(context.exception).lower())

    def test_invalid_json_combination_3(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"int": 1.2}'
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected integer in 'int'", str(context.exception).lower())

    def test_invalid_json_format(self):
        """Test error handling for invalid JSON format"""
        param = '{"int": 42'  # Missing closing brace
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("Invalid JSON", str(context.exception))

    def test_invalid_json_syntax(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"int": }'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("Invalid JSON", str(context.exception))

    def test_invalid_json_key(self):
        """Test error handling for invalid JSON syntax"""
        param = "{}"  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("Unknown JSON", str(context.exception))

    def test_invalid_constructor_json(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"constructor": "hi", "fields": []}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn(
            "expected integer in 'constructor'", str(context.exception).lower()
        )

    def test_invalid_constructor_field_json(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"constructor": 0}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected key 'fields'", str(context.exception).lower())

    def test_invalid_constructor_fields(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"constructor": 0, "fields": 2}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected a list", str(context.exception).lower())

    def test_invalid_map(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"map": [{"k": 0}]}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected a dictionary", str(context.exception).lower())

    def test_invalid_map_2(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"map": {"k": 0}}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected a list", str(context.exception).lower())

    def test_invalid_list(self):
        """Test error handling for invalid JSON syntax"""
        param = '{"list": 1}'  # Invalid JSON syntax
        with self.assertRaises(ValueError) as context:
            data_from_json(param)
        self.assertIn("expected a list", str(context.exception).lower())

    @parameterized.expand(
        [
            ("(case (con unit ()) (con integer 42))", BuiltinInteger(42)),
            (
                "(case (con bool False) (con integer 0) (error))",
                BuiltinInteger(0),
            ),
            (
                "(case (con bool True) (error) (con integer 1))",
                BuiltinInteger(1),
            ),
            ("(case (con bool False) (con integer 0))", BuiltinInteger(0)),
            (
                "(case (con integer 0) (con integer 42) (error))",
                BuiltinInteger(42),
            ),
            (
                "(case (con integer 1) (error) (con integer 43) (error))",
                BuiltinInteger(43),
            ),
            (
                "(case (con (list integer) [1, 2, 3]) (lam x (lam xs x)) (error))",
                BuiltinInteger(1),
            ),
            (
                "(case (con (list integer) [1, 2, 3]) (lam x (lam xs xs)) (error))",
                BuiltinList([BuiltinInteger(2), BuiltinInteger(3)]),
            ),
            (
                "(case (con (list integer) [1]) (lam x (lam xs xs)))",
                BuiltinList([], BuiltinInteger(0)),
            ),
            (
                "(case (con (list integer) []) (lam x (lam xs (error))) (con integer -1))",
                BuiltinInteger(-1),
            ),
            (
                "(case (con (list integer) [1, 2, 3]) (lam x (lam xs x)))",
                BuiltinInteger(1),
            ),
            (
                "(case (con (pair integer bool) (42, False)) (lam l (lam r l)))",
                BuiltinInteger(42),
            ),
            (
                "(case (con (pair integer bool) (42, False)) (lam l (lam r r)))",
                BuiltinBool(False),
            ),
        ]
    )
    def test_case_builtins(self, term, expected):
        program = parse(f"(program 1.1.0 {term})")
        res = eval(program).result
        self.assertEqual(res, expected)

    @parameterized.expand(
        [
            "(case (con unit ()))",
            "(case (con unit ()) (con integer 1) (con integer 2))",
            "(case (con bool False))",
            "(case (con bool True) (con integer 0))",
            "(case (con bool False) (con integer 0) (con integer 1) (con integer 2))",
            "(case (con bool True) (con integer 0) (con integer 1) (con integer 2))",
            "(case (con integer 0))",
            "(case (con integer 3) (con integer 42) (con integer 43) (con integer 44))",
            "(case (con integer -1) (con integer 42) (con integer 43) (con integer 44))",
            "(case (con (list integer) []))",
            "(case (con (list integer) []) (lam x (lam xs x)))",
            "(case (con (list integer) [1]) (lam x (lam xs x)) (con integer 0) (con integer 1))",
            "(case (con (list integer) [1, 2]) (con integer -1))",
            "(case (con (list integer) [1, 2]) (con integer -1) (con integer -1))",
            "(case (con (pair integer bool) (42, False)))",
            "(case (con (pair integer bool) (42, False)) (lam l (lam r r)) (lam l (lam r r)))",
            "(case (con (pair integer bool) (42, False)) (lam l l))",
            '(case (con string "a") (con integer 0))',
            "(case (con bytestring #ab) (con integer 0))",
            "(case (con data (Constr 0 [])) (lam fs fs))",
            "(case (con data (I 42)) (con integer 0))",
            "(case (lam x x) (lam x x) (lam x x))",
        ]
    )
    def test_case_builtins_errors(self, term):
        program = parse(f"(program 1.1.0 {term})")
        res = eval(program).result
        self.assertIsInstance(res, RuntimeError)

    @parameterized.expand(
        [
            "(con (array integer) [1, -2, 3])",
            "(con (array bool) [])",
            "(con (array (list (pair integer data))) [[(1, I 2)], []])",
            "(con (list (array bytestring)) [[#00, #], []])",
            "(builtin expModInteger)",
            "(builtin dropList)",
            "(builtin lengthOfArray)",
            "(builtin listToArray)",
            "(builtin indexArray)",
            "(builtin bls12_381_G1_multiScalarMul)",
            "(builtin bls12_381_G2_multiScalarMul)",
            "(builtin multiIndexArray)",
        ]
    )
    def test_flat_roundtrip_arrays_and_new_builtins(self, term):
        p = parse(f"(program 1.1.0 {term})")
        self.assertEqual(dumps(unflatten(flatten(p))), dumps(p))

    def test_flat_array_type_tag(self):
        # array types are encoded as the application of type tag 12 (ProtoArray)
        # like lists (tag 5): [7, 12, elem] vs [7, 5, elem]
        # version 1.1.0 | term tag 0100 | types 1 0111 1 1100 1 0000 0 | value 1 00000010 0 | pad
        arr = flatten(parse("(program 1.1.0 (con (array integer) [1]))"))
        self.assertEqual(arr.hex(), "470101004bf20811")
        lst = flatten(parse("(program 1.1.0 (con (list integer) [1]))"))
        self.assertEqual(lst.hex(), "470101004bd60811")

    @parameterized.expand(
        [
            (BuiltInFun.ExpModInteger, 87),
            (BuiltInFun.DropList, 88),
            (BuiltInFun.LengthOfArray, 89),
            (BuiltInFun.ListToArray, 90),
            (BuiltInFun.IndexArray, 91),
            (BuiltInFun.Bls12_381_G1_MultiScalarMul, 92),
            (BuiltInFun.Bls12_381_G2_MultiScalarMul, 93),
            (BuiltInFun.MultiIndexArray, 101),
        ]
    )
    def test_new_builtin_flat_tags(self, builtin, tag):
        self.assertEqual(builtin.value, tag)

    @parameterized.expand(
        [
            # version 1.1.0 | term tag 0100 | types 1 0111 1 0101 1 <tag> 0 | value 0 | pad
            ("bls12_381_G1_element", "460101004bd721"),
            ("bls12_381_G2_element", "460101004bd741"),
            ("bls12_381_mlresult", "460101004bd761"),
        ]
    )
    def test_flat_bls_type_tags(self, typ, expected):
        # the BLS12-381 types have type tags 9, 10 and 11, so empty lists of them can be encoded
        p = parse(f"(program 1.1.0 (con (list {typ}) []))")
        self.assertEqual(flatten(p).hex(), expected)
        self.assertEqual(dumps(unflatten(flatten(p))), dumps(p))

    def test_flat_bls_element_encoding_fails(self):
        g1 = BuiltinBLS12381G1Element(BlstP1Element())
        for c in (
            g1,
            BuiltinList([g1]),
            BuiltinPair(BuiltinInteger(0), g1),
            BuiltinBLS12381G2Element(BlstP2Element()),
            BuiltinBLS12381Mlresult(BlstFP12Element()),
        ):
            with self.assertRaises(ValueError):
                flatten(Program((1, 1, 0), c))

    @parameterized.expand(
        [
            # a bls12_381_G1_element constant: types 1 1001 0
            ("constant", "0101004c81"),
            # a list with one bls12_381_G1_element: types 1 0111 1 0101 1 1001 0, value 1 ...
            ("list element", "0101004bd729"),
        ]
    )
    def test_flat_bls_element_decoding_fails(self, _, raw):
        with self.assertRaises(ValueError):
            unflatten(cbor2.dumps(bytes.fromhex(raw)))

    def test_pre_evaluation_keeps_bls_elements_unevaluated(self):
        # BLS12-381 elements can not be serialized, so they must not be folded into constants
        g1 = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
        p = parse(
            f"(program 1.1.0 (lam x [(builtin bls12_381_G1_compress) [[(builtin bls12_381_G1_add) [(builtin bls12_381_G1_uncompress) (con bytestring #{g1})]] [(builtin bls12_381_G1_uncompress) x]]]))"
        )
        opt = pre_evaluation.PreEvaluationOptimizer().visit(p)
        self.assertEqual(dumps(unflatten(flatten(opt))), dumps(unflatten(flatten(p))))
        # serializable results are still folded
        p = parse(
            f"(program 1.1.0 [(builtin bls12_381_G1_compress) [(builtin bls12_381_G1_uncompress) (con bytestring #{g1})]])"
        )
        opt = pre_evaluation.PreEvaluationOptimizer().visit(p)
        self.assertEqual(dumps(opt.term), f"(con bytestring #{g1})")

    def test_case_on_array_fails(self):
        program = parse("(program 1.1.0 (case (con (array integer) [1]) (lam x x)))")
        self.assertIsInstance(eval(program).result, Exception)

    def test_value_flat_encoding(self):
        p = parse("(program 1.1.0 (con value [(#aa, [(#bb, 5)])]))")
        # hand-derived: version, const tag, type [13], cons, filler+bytes aa,
        # cons, filler+bytes bb, zigzag(5), nil, nil, padding
        self.assertEqual(
            flatten(p).hex(),
            "4e" + "010100" + "4ea1" + "01aa00" + "81" + "01bb00" + "0a01",
        )

    @parameterized.expand(
        [
            "(con value [])",
            "(con value [(#, [(#, 1)])])",
            "(con value [(#, [(#, -170141183460469231731687303715884105728), (#00, 170141183460469231731687303715884105727)]), (#aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, [(#bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb, 3)])])",
            "(con (list value) [[], [(#aa, [(#bb, -5)])]])",
            "(con (pair value integer) ([(#aa, [(#bb, -5)])], 1))",
        ]
    )
    def test_value_flat_roundtrip(self, term):
        p = parse(f"(program 1.1.0 {term})")
        self.assertEqual(p, unflatten(flatten(p)))
        self.assertEqual(dumps(p), dumps(parse(dumps(p))))

    @parameterized.expand(
        [
            ("unordered currencies", ((b"\x02", ((b"", 1),)), (b"\x01", ((b"", 1),)))),
            ("duplicate currencies", ((b"\x01", ((b"", 1),)), (b"\x01", ((b"a", 1),)))),
            ("unordered tokens", ((b"", ((b"\x02", 1), (b"\x01", 1))),)),
            ("duplicate tokens", ((b"", ((b"\x01", 1), (b"\x01", 2))),)),
            ("empty tokens", ((b"", ()),)),
            ("zero quantity", ((b"", ((b"", 0),)),)),
            ("overflow", ((b"", ((b"", 2**127),)),)),
            ("underflow", ((b"", ((b"", -(2**127) - 1),)),)),
            ("currency too long", ((b"a" * 33, ((b"", 1),)),)),
            ("token too long", ((b"", ((b"a" * 33, 1),)),)),
        ]
    )
    def test_value_flat_decode_invalid(self, _, raw):
        # BuiltinValue's constructor does not validate, so we can encode invalid values
        p = Program((1, 1, 0), BuiltinValue(raw))
        encoded = flatten(p)
        with self.assertRaises(ValueError):
            unflatten(encoded)

    @parameterized.expand(
        [
            ("insertCoin", 94, 4),
            ("lookupCoin", 95, 3),
            ("unionValue", 96, 2),
            ("valueContains", 97, 2),
            ("valueData", 98, 1),
            ("unValueData", 99, 1),
            ("scaleValue", 100, 2),
            ("policies", 102, 1),
            ("assetCount", 103, 1),
            ("keepPolicies", 104, 2),
            ("dropPolicies", 105, 2),
        ]
    )
    def test_value_builtin_tags(self, name, tag, arity):
        p = parse(f"(program 1.1.0 (builtin {name}))")
        self.assertEqual(p.term.builtin.value, tag)
        self.assertEqual(BuiltInFunForceMap[p.term.builtin], 0)
        self.assertEqual(BuiltInFunEvalMap[p.term.builtin].__code__.co_argcount, arity)
        self.assertEqual(p, unflatten(flatten(p)))
        self.assertEqual(dumps(p.term), f"(builtin {name})")

    @parameterized.expand(
        [
            ("[]", 0, 0, 1, 0),
            ("[(#, [(#, 1)])]", 1, 1, 1, 2),
            ("[(#, [(#, 1), (#01, 1), (#02, -1)]), (#01, [(#, 1)])]", 4, 2, 2, 4),
            (
                "[(#, [(#, 1)]), (#01, [(#, 1)]), (#02, [(#, 1)]), (#03, [(#, 1), (#01, 1), (#02, 1), (#03, 1)])]",
                7,
                4,
                3,
                6,
            ),
        ]
    )
    def test_value_size_measures(self, v, total, outer, outer_depth, max_depth):
        val = parse(f"(program 1.1.0 (con value {v}))").term
        self.assertEqual(val.ex_mem(), total)
        self.assertEqual(val.outer_size(), outer)
        self.assertEqual(val.outer_depth(), outer_depth)
        self.assertEqual(val.max_depth(), max_depth)

    def test_data_node_count(self):
        d = parse(
            "(program 1.1.0 (con data (Map [(B #aa, Map [(B #bb, I 1), (B #cc, I 2)])])))"
        ).term
        self.assertEqual(data_node_count(d), 7)
        self.assertEqual(BuiltInFunArgSizeMap[BuiltInFun.UnValueData]([d]), [7])

    def test_value_case_fails(self):
        program = parse("(program 1.1.0 (case (con value []) (con integer 0)))")
        self.assertIsInstance(eval(program).result, RuntimeError)
