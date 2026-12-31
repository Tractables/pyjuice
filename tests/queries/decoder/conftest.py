"""What the decoder sessions' tests share."""
import contextlib

import pyjuice as juice
from pyjuice.queries.decoder import session


@contextlib.contextmanager
def opened(pc, **options):
    """``juice.decoder(...)`` with per-sample inputs among its options: the session's from before its first query on, as if a call had given them (every call of a session may give some:
    ``told_test.py``)."""
    inputs = {k: options.pop(k) for k in session._input_keywords(pc) if options.get(k) is not None}
    sums = {k: inputs.pop(k) for k in ("sum_external_params", "external_params", "child_mass") if k in inputs}
    with juice.decoder(pc, **{k: v for k, v in options.items() if v is not None}) as decoder:
        if sums or inputs:
            given = decoder._params_of_call(sums.get("sum_external_params"), sums.get("external_params"), None, sums.get("child_mass"))
            decoder._begin(None, None, given, None, None, sums.get("child_mass"), decoder._inputs_of_call(inputs))
        yield decoder
