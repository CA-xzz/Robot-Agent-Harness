"""Execute a small Python policy language with bounded loops and skill-only calls."""
import ast
import math
import sys
import time


class PolicyError(RuntimeError):
    pass


ALLOWED = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
    ast.Call, ast.keyword, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.FloorDiv, ast.Mod, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.IfExp,
)


def bounded_range(*args):
    r = range(*args)
    if len(r) > 100:
        raise PolicyError("A loop may have at most 100 iterations")
    return r


SAFE_BUILTINS = dict(range=bounded_range, len=len, min=min, max=max, abs=abs,
                     enumerate=enumerate, bool=bool, int=int, float=float, str=str)


def validate_value(value, depth=0):
    if depth > 12:
        raise PolicyError("Policy data nesting limit exceeded")
    if isinstance(value, (str, list, tuple, dict)) and len(value) > 24000:
        raise PolicyError("Policy data size limit exceeded")
    if isinstance(value, int) and value.bit_length() > 128:
        raise PolicyError("Policy integer size limit exceeded")
    if isinstance(value, float) and not math.isfinite(value):
        raise PolicyError("Policy computed a nonfinite number")
    if isinstance(value, dict):
        for v in value.values():
            validate_value(v, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            validate_value(v, depth + 1)


def bounded_numeric(operation, left, right):
    if type(left) not in (int, float) or type(right) not in (int, float):
        raise PolicyError("Multiplication and modulo require numeric operands")
    validate_value(left)
    validate_value(right)
    value = left * right if operation == "multiply" else left % right
    validate_value(value)
    return value


class NumericOperations(ast.NodeTransformer):
    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Mult, ast.Mod)) and isinstance(node.target, ast.Name):
            operation = "multiply" if isinstance(node.op, ast.Mult) else "modulo"
            value = ast.Call(func=ast.Name(id="_numeric", ctx=ast.Load()), args=[
                ast.Constant(operation), ast.Name(id=node.target.id,ctx=ast.Load()), node.value], keywords=[])
            return ast.copy_location(ast.Assign(targets=[node.target],value=value),node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Mult, ast.Mod)):
            operation = "multiply" if isinstance(node.op, ast.Mult) else "modulo"
            return ast.copy_location(ast.Call(func=ast.Name(id="_numeric", ctx=ast.Load()),
                args=[ast.Constant(operation), node.left, node.right], keywords=[]), node)
        return node


class ExecutionRuntime:
    def __init__(self, registry, timeout_seconds=900, max_operations=10000):
        self.registry = registry
        self.timeout_seconds = timeout_seconds
        self.max_operations = max_operations

    def validate(self, source):
        if not isinstance(source, str) or len(source) > 24000:
            raise PolicyError("Policy must be a string of at most 24000 characters")
        tree = ast.parse(source, filename="<policy>", mode="exec")
        if sum(1 for _ in ast.walk(tree)) > 3000:
            raise PolicyError("Policy syntax is too large")
        names = set(self.registry.skills) | set(SAFE_BUILTINS)
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED):
                raise PolicyError(f"Unsupported syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                raise PolicyError("Private names are unavailable")
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in names:
                raise PolicyError("Cannot overwrite a skill or builtin")
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in names):
                raise PolicyError("Only registered skills and approved builtins may be called")
            if isinstance(node, ast.keyword) and node.arg is None:
                raise PolicyError("Keyword unpacking is unavailable")
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                raise PolicyError("Mutating returned observations is unavailable")
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str) and len(node.value) > 4000:
                    raise PolicyError("String is too long")
                if isinstance(node.value, (float, int)) and abs(node.value) > 1e6:
                    raise PolicyError("Numeric constant is too large")
        tree = ast.fix_missing_locations(NumericOperations().visit(tree))
        return compile(tree, "<policy>", "exec")

    def execute(self, source):
        code = self.validate(source)
        deadline = time.monotonic() + self.timeout_seconds
        operations = 0

        def trace(frame, event, arg):
            nonlocal operations
            if frame.f_code.co_filename != "<policy>":
                return None
            if event in ("line", "call"):
                operations += 1
                if operations > self.max_operations or time.monotonic() > deadline:
                    raise PolicyError("Policy exceeded its operation or time budget")
                for name, value in frame.f_locals.items():
                    if name not in self.registry.skills and name != "__builtins__":
                        validate_value(value)
            return trace

        def invoke_skill(name, *args, **kwargs):
            # Trace generated Python only. Tracing every simulator/model line
            # adds substantial overhead and changes the timing comparison.
            active_trace = sys.gettrace()
            sys.settrace(None)
            try:
                return self.registry.call(name, *args, **kwargs)
            finally:
                sys.settrace(active_trace)

        namespace = {"__builtins__": SAFE_BUILTINS, "_numeric": bounded_numeric}
        for name in self.registry.skills:
            namespace[name] = lambda *a, _name=name, **k: invoke_skill(_name, *a, **k)
        previous = sys.gettrace()
        try:
            sys.settrace(trace)
            exec(code, namespace, namespace)
        finally:
            sys.settrace(previous)
        return {"operations": operations}
