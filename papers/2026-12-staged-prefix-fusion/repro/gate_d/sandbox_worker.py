"""Sandboxed read-only single-use subprocess for regex search and Python evaluation over in-memory public RFC files."""
import sys
sys.dont_write_bytecode = True

import ast
import bisect
import collections
import collections.abc
import ctypes
import fnmatch
import functools
import io
import itertools
import json
import math
import operator
import re
import resource
import signal
import statistics
import string
import textwrap
import types


def _activate_os_sandbox() -> None:
    signal.alarm(23)
    for kind, soft, hard in (
        (resource.RLIMIT_CPU, 16, 17),
        (resource.RLIMIT_CORE, 0, 0),
        (resource.RLIMIT_FSIZE, 0, 0),
    ):
        resource.setrlimit(kind, (soft, hard))
    sandbox = ctypes.CDLL("/usr/lib/libsandbox.dylib")
    err = ctypes.c_char_p()
    if sandbox.sandbox_init(b"(version 1)(deny default (with no-log))", 0, ctypes.byref(err)):
        raise PermissionError("sandbox_init failed")
    try:
        open("sandbox_worker.py").close()
    except PermissionError:
        return
    raise RuntimeError("sandbox verification failed")


def _expose(mod, names: str):
    return types.SimpleNamespace(**{n: getattr(mod, n) for n in names.split()})


class _PublicFiles(collections.abc.Mapping):
    def __init__(self, store: dict, accessed: set):
        self._store = store
        self._accessed = accessed

    def __getitem__(self, name: str):
        val = self._store[name]
        self._accessed.add(name)
        return val

    def __iter__(self):
        return iter(self._store)

    def __len__(self):
        return len(self._store)


def _run_python(source: str, corpus: dict, files_map: _PublicFiles, out_buf: io.StringIO, ceiling: int) -> None:
    sections_list = json.loads(corpus.get("sections.json", "[]"))
    rfc_catalog_list = json.loads(corpus.get("rfc_catalog.json", "[]"))
    errata_catalog_list = json.loads(corpus.get("errata_catalog.json", "[]"))
    line_cache = {}
    locations = {(x["rfc"], x["section"]): (x["file"], x["first"], x["last"]) for x in sections_list}

    def match_paths(pattern: str, recursive: bool = False):
        pat = pattern.removeprefix("./").removeprefix("**/") or "*"
        return [p for p in corpus if fnmatch.fnmatchcase(p, pat)]

    class _GlobMod:
        glob = staticmethod(match_paths)
        __call__ = staticmethod(match_paths)

    def read_fn(name: str) -> str:
        return files_map[name.removeprefix("./")]

    def open_fn(name: str, mode: str = "r", encoding: str = "utf-8"):
        if mode not in ("r", "rt") or encoding not in ("utf-8", "utf8", None):
            raise PermissionError("read-only utf-8 mode required")
        return io.StringIO(read_fn(name))

    def section_text(rfc, section) -> str:
        path, first, last = locations[(int(rfc), str(section))]
        if path not in line_cache:
            line_cache[path] = files_map[path].split("\n")
        return "\n".join(line_cache[path][first - 1 : last])

    def show(*items, sep=" ", end="\n", flush=False):
        rem = ceiling - out_buf.tell()
        if rem <= 0:
            return
        txt = sep.join(map(str, items)) + end
        txt = re.sub(r" at 0x[0-9a-fA-F]{8,}(?=>)", "", txt)
        out_buf.write(txt[:rem])

    modules = {
        "re": _expose(
            re,
            "search fullmatch match findall finditer sub subn split compile escape "
            "I S X M A U L IGNORECASE ASCII MULTILINE DOTALL VERBOSE error Pattern Match",
        ),
        "json": _expose(json, "loads dumps load JSONDecodeError"),
        "math": _expose(math, "ceil floor isclose prod sqrt log log2 exp pi log10 inf fsum"),
        "itertools": _expose(
            itertools,
            "chain zip_longest permutations combinations islice product groupby pairwise "
            "accumulate combinations_with_replacement repeat count compress takewhile dropwhile",
        ),
        "collections": _expose(collections, "Counter defaultdict deque OrderedDict"),
        "fnmatch": _expose(fnmatch, "fnmatch fnmatchcase filter"),
        "glob": _GlobMod(),
        "io": _expose(io, "StringIO BytesIO"),
        "functools": _expose(functools, "reduce partial lru_cache cache"),
        "operator": _expose(operator, "itemgetter add mul sub countOf"),
        "statistics": _expose(statistics, "mean median stdev pstdev fmean quantiles"),
        "textwrap": _expose(textwrap, "dedent indent wrap fill shorten"),
        "string": _expose(string, "digits ascii_letters ascii_lowercase ascii_uppercase punctuation whitespace"),
        "bisect": _expose(bisect, "bisect bisect_left bisect_right insort"),
    }

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules or any(s.startswith("_") or s == "*" for s in fromlist or ()):
            raise PermissionError(f"Module not allowed: {name}")
        return modules[name]

    tree = ast.parse(source, filename="<script>")
    forbidden = (
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Await,
        ast.Global,
        ast.Nonlocal,
        ast.TemplateStr,
        ast.TypeAlias,
        ast.YieldFrom,
    )
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise PermissionError("Forbidden AST construct")
        if isinstance(node, ast.Attribute):
            if (
                not isinstance(node.ctx, ast.Load)
                or (node.attr.startswith("_") and node.attr != "__name__")
                or node.attr.startswith(("gi_", "cr_", "ag_", "tb_", "f_"))
                or node.attr
                in {
                    "format",
                    "format_map",
                    "mro",
                    "send",
                    "throw",
                    "write",
                    "writelines",
                    "register",
                    "with_traceback",
                }
            ):
                raise PermissionError(f"Forbidden attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PermissionError("Forbidden dunder identifier")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise PermissionError("Decorators not permitted")

    builtin_names = (
        "abs all any ascii bin bool bytearray bytes callable chr complex format hex oct slice dict divmod "
        "enumerate filter float frozenset int isinstance iter len list map max min next ord pow range repr "
        "reversed round set sorted str sum tuple zip ArithmeticError LookupError AttributeError OverflowError "
        "RuntimeError AssertionError NameError BaseException Exception IndexError KeyError ValueError StopIteration TypeError"
    )
    safe_builtins = {n: getattr(sys.modules["builtins"], n) for n in builtin_names.split()}
    safe_builtins.update(print=show, open=open_fn, type=lambda v: type(v), __import__=safe_import)

    scope = dict(
        modules,
        files=files_map,
        glob=_GlobMod(),
        read=read_fn,
        sections=sections_list,
        section_text=section_text,
        rfc_catalog=rfc_catalog_list,
        errata_catalog=errata_catalog_list,
        __builtins__=safe_builtins,
    )
    compiled = compile(tree, "<script>", "exec")

    def audit_hook(event, args):
        if event != "exec" or args[0] is not compiled:
            raise PermissionError("Blocked runtime audit event")

    sys.addaudithook(audit_hook)
    exec(compiled, scope)


def _run_regex_search(action: dict, corpus: dict, ceiling: int) -> dict:
    pat = action["pattern"]
    regex = re.compile(pat)
    glob_pat = action["glob"].removeprefix("./").removeprefix("**/") or "*"
    offset, limit = action["offset"], action["limit"]
    hits, count, size = [], 0, 0
    for path in [p for p in corpus if fnmatch.fnmatchcase(p, glob_pat)]:
        for line_no, text in enumerate(corpus[path].removesuffix("\n").split("\n"), 1):
            if regex.search(text):
                count += 1
                if count <= offset:
                    continue
                if len(hits) >= limit or size >= ceiling:
                    return {"hits": hits, "more": True}
                hits.append((path, line_no))
                size += len(text) + 1
    return {"hits": hits, "more": False}


def main() -> None:
    corpus, action, ceiling = json.load(sys.stdin)
    out_buf = io.StringIO()
    accessed = set()
    files_map = _PublicFiles(corpus, accessed)
    result = {}
    try:
        _activate_os_sandbox()
    except BaseException:
        sys.exit(3)
    try:
        if action["op"] == "python":
            _run_python(action["script"], corpus, files_map, out_buf, ceiling)
        else:
            result = _run_regex_search(action, corpus, ceiling)
    except BaseException as exc:
        result["error"] = type(exc).__name__
        if isinstance(exc, NameError) and getattr(exc, "name", None) and exc.name.isidentifier() and not exc.name.startswith("_"):
            result["unknown_name"] = exc.name
        if isinstance(exc, SyntaxError):
            result["line"] = exc.lineno
    if action["op"] == "python":
        result.update(text=out_buf.getvalue(), accessed=sorted(accessed))
        if out_buf.tell() >= ceiling:
            result["notice"] = "Output truncated. Print successive slices to continue."
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
