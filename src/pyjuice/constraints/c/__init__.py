"""The host's side of a call in C++ (``front.cpp``): what it says, as the backends read it.

Built on first use -- plain host C++ against PyTorch's headers, no CUDA compiler -- and None where it cannot be (no compiler or ninja, a failed build) or is switched off (``PYJUICE_NATIVE_BIND=0``, as the launches'
own, :mod:`pyjuice.utils.c`): Python reads the calls then, as it does whatever the module leaves.
"""

import os
import warnings

from pyjuice.utils import c as launches

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_module = None
_attempted = False


def front():
    """The C++ module, built and loaded once, or None (warns once if the build fails)."""
    global _module, _attempted
    if not _attempted:
        _attempted = True
        if launches.ENABLED:
            from pyjuice.utils.cuda_ext import jit_load
            try:
                _module = jit_load("pyjuice_constraints_front", [os.path.join(_THIS_DIR, "front.cpp")], extra_cflags = ["-O3"], verbose = False)
            except Exception as e:
                warnings.warn(f"pyjuice's C++ reading of a constrained query's inputs failed to build ({type(e).__name__}: {e}); they are read in Python.", RuntimeWarning)
    return _module
