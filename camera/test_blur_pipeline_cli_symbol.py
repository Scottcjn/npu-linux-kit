# Regression guard for the blur_pipeline CLI / self-verify design symbol.
#
# blur_pipeline.py was adapted from AMD's `edge_detect` IRON example. The design
# it actually defines is `blur` (see `def blur(...)` and
# `from blur_pipeline import blur` in npu_camera_daemon.py / test_blur.py), but
# `_run_and_verify()` and `main()` still called the old name `edge_detect`,
# which is never defined or imported in this module. Because the module imports
# `aie.iron` at the top, a host without the NPU toolchain fails at that import
# first (so CI's import-boundary check stays green) -- but on a real NPU box
# `python blur_pipeline.py` reaches main() and dies with
# `NameError: name 'edge_detect' is not defined` instead of running the design.
#
# This test is pure-AST (no aie/NPU toolchain, no numpy) so it runs anywhere,
# and it asserts the design symbol the CLI hands to the NPU is one the module
# actually defines.
import ast
import builtins
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "blur_pipeline.py")


def _module_bound_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
    return names


def _cli_referenced_names(tree):
    """Bare names called (or handed to run_design_cli) inside the CLI paths."""
    refs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("_run_and_verify", "main"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    refs.add(sub.func.id)
                    # run_design_cli(<design>, ...) -> first positional arg is the design fn
                    if sub.func.id == "run_design_cli" and sub.args and isinstance(sub.args[0], ast.Name):
                        refs.add(sub.args[0].id)
    return refs


def test_cli_design_symbol_is_defined():
    tree = ast.parse(open(SRC, encoding="utf-8").read())
    bound = _module_bound_names(tree)
    assert "blur" in bound, "expected the design function `blur` to be defined"
    refs = _cli_referenced_names(tree)
    assert "edge_detect" not in refs, (
        "blur_pipeline.py references undefined `edge_detect` (leftover from the "
        "AMD edge_detect example) in its CLI/self-verify path; it should call `blur`"
    )
    undefined = {r for r in refs if r not in bound and not hasattr(builtins, r)}
    assert not undefined, f"CLI/self-verify references undefined names: {sorted(undefined)}"


if __name__ == "__main__":
    test_cli_design_symbol_is_defined()
    print("OK: blur_pipeline CLI design symbol is defined")
