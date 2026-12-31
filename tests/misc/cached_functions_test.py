"""
What the functions that numba compiles and keeps on disk (``njit(cache = True)``) may not use together.

Numba tells the helpers it makes for ``np.sort`` and for ``np.argsort`` apart by a number alone, which counts from 1 in
every process: their other names and their arguments' types are the same. Two functions kept by two processes, one that
sorts and one that takes the order, may hold helpers of one name, and a process that loads both runs one's in the other: it
reads int32 numbers as int64 ones, and dies of an address (seen in ``layout._columns_of`` beside ``automata._sorted_states``).
So pyjuice's have one of the two alone, ``np.argsort``.
"""

import ast
import pathlib

import pytest

import pyjuice

SORTS = {"sort", "sorted", "unique", "median", "partition", "percentile", "quantile"}          # (of numba's, those made of its `np.sort`)


def cached_functions(tree):
    """The functions of a module that numba keeps on disk."""
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            for d in f.decorator_list:
                if isinstance(d, ast.Call) and ast.unparse(d.func).endswith("njit") and any(k.arg == "cache" for k in d.keywords):
                    yield f


def sorts_in(f):
    """The calls of a function that numba compiles to its ``np.sort``: ``np.sort(a)``, ``a.sort()``, ``sorted(a)``, .."""
    for call in ast.walk(f):
        if isinstance(call, ast.Call):
            name = call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id if isinstance(call.func, ast.Name) else None
            if name in SORTS:
                yield f"line {call.lineno}: {ast.unparse(call)}"


def test_cached_functions_take_orders_and_never_sort():
    root, seen, found = pathlib.Path(pyjuice.__file__).parent, 0, []
    for path in sorted(root.rglob("*.py")):
        for f in cached_functions(ast.parse(path.read_text())):
            seen += 1
            found += [f"{path.relative_to(root)}, {f.name}, {what}" for what in sorts_in(f)]
    assert seen > 100                                               # (the search finds them)
    assert not found, "np.argsort in place of: " + "; ".join(found)


@pytest.mark.parametrize("body, found", [("y = np.sort(x)", 1), ("x.sort()", 1), ("y = np.unique(x)", 1), ("y = x[np.argsort(x)]", 0),
                                         ("k = np.searchsorted(x, 3)", 0)])
def test_the_search(body, found):
    tree = ast.parse(f"@njit(parallel = True, cache = True)\ndef f(x):\n    {body}\n\ndef g(x):\n    x.sort()\n")
    assert [f.name for f in cached_functions(tree)] == ["f"]
    assert len(list(sorts_in(tree.body[0]))) == found
