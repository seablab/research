"""Single-use isolated inspection worker. No ambient environment or file handles."""
import ast
import collections
import fnmatch
from pathlib import PurePosixPath
import io
import itertools
import json
import math
import re
import resource
import signal
import sys
import types

# No network, filesystem, subprocess, or dynamically generated Python. Only the
# controlled parse/compile below reaches the interpreter. Modules are facades.
def audit(event, args):
    if event in ("open", "import", "os.system", "os.chdir", "os.listdir", "os.scandir") or event.startswith(
            ("socket.", "subprocess.", "ctypes.", "os.exec", "os.spawn", "os.fork")):
        raise PermissionError()


def paths(pattern):
    if pattern.startswith("./"):
        pattern = pattern[2:]
    return [p for p in files if PurePosixPath(p).full_match(pattern)]


def read_file(name, mode="r", encoding="utf-8"):
    if mode not in ("r", "rt") or encoding not in ("utf-8", "utf8"):
        raise PermissionError()
    return io.StringIO(files[str(name).removeprefix("./")])


def view(module, names):
    return types.SimpleNamespace(**{k:getattr(module,k) for k in names.split()})


def load_module(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules or any(x.startswith("_") for x in (fromlist or ())):
        raise PermissionError()
    return modules[name]


def show(*items, sep=" ", end="\n"):
    s = sep.join(str(x) for x in items)+end
    if len(s)+out.tell() > 60000:
        raise OverflowError()
    out.write(s)


def run(source):
    # No class definitions, exception introspection, dunder access, format
    # traversal, attribute stores, decorators, user bytecode or reflective APIs.
    tree = ast.parse(source)
    banned = (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal,
              ast.Try, ast.TryStar, ast.Raise, ast.Await, ast.Delete)
    for node in ast.walk(tree):
        if isinstance(node,banned):
            raise PermissionError()
        if isinstance(node,ast.Attribute):
            if (node.attr.startswith("_") or node.attr in {
                    "format", "format_map", "mro", "gi_frame", "gi_code", "gi_yieldfrom",
                    "ag_frame", "cr_frame", "tb_frame", "f_globals", "f_locals", "f_builtins",
                    "f_back", "f_code", "send", "throw", "subclasses", "register", "write", "writelines"}
                or not isinstance(node.ctx, ast.Load)):
                raise PermissionError()
        if isinstance(node,ast.Name) and node.id.startswith("_") and node.id != "_":
            raise PermissionError()
        if isinstance(node,ast.alias) and (node.name.startswith("_") or node.name == "*"):
            raise PermissionError()
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise PermissionError()
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            raise PermissionError()
    allowed = "abs all any bool dict enumerate filter float int isinstance len list map max min next range repr reversed round set slice sorted str sum tuple zip iter ord chr frozenset"
    safe = {name:getattr(sys.modules["builtins"], name) for name in allowed.split()}
    safe.update(print=show, open=read_file, __import__=load_module)
    env = dict(files=types.MappingProxyType(files), read=lambda name:read_file(name).read(), glob=paths,
               __builtins__=safe)
    exec(compile(tree, "<inspection>", "exec"), env)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (3,4))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (3,3))
    for typ in (resource.RLIMIT_DATA, resource.RLIMIT_AS):
        try:
            resource.setrlimit(typ, (768*1024**2,768*1024**2))
        except (OSError, ValueError):
            pass
    signal.alarm(6)
    out = io.StringIO()
    modules = dict(
        re=view(re,"search findall finditer fullmatch match sub split compile escape I M S X IGNORECASE MULTILINE DOTALL"),
        json=view(json,"loads dumps"), fnmatch=view(fnmatch,"fnmatch fnmatchcase filter"),
        math=view(math,"sqrt ceil floor isclose log prod"),
        itertools=view(itertools,"chain combinations permutations product groupby islice"),
        collections=view(collections,"Counter defaultdict deque"),
        ast=view(ast,"parse walk dump literal_eval iter_child_nodes get_source_segment AST Name Assign Constant FunctionDef ImportFrom Call If Compare Attribute"),
        glob=types.SimpleNamespace(glob=lambda pattern,recursive=True: paths(pattern)))
    files, action = json.load(sys.stdin)
    sys.addaudithook(audit)
    try:
        if action["op"] == "python":
            run(action["script"])
            result = dict(stdout=out.getvalue())
        else:
            regex = re.compile(action["pattern"])
            count, start, limit = 0, action["offset"], action["limit"]
            hits = []
            for path in paths("**" if action["glob"]=="*" else action["glob"]):
                for i,line in enumerate(files[path].splitlines(),1):
                    if regex.search(line):
                        if count >= start:
                            hits.append(f"{path}:{i}:{line[:440]}")
                        count += 1
                        if len(hits) > limit:
                            break
                if len(hits) > limit:
                    break
            result = dict(matches=hits[:limit],next_offset=start+limit if len(hits)>limit else None)
    except BaseException as exc:
        result = dict(error=type(exc).__name__,stdout=out.getvalue()[:4000])
    sys.stdout.write(json.dumps(result))
