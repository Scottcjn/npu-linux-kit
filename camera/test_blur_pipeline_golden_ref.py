# Regression tests for blur_pipeline's self-verify golden reference.
#
# _run_and_verify() used to compare the blur() design's output against
# _edge_detect_ref() -- a Laplacian edge-detect + threshold + highlight
# pipeline that shares no math with the Gaussian blur the design actually
# computes. #2 fixed the CLI NameError crash (edge_detect -> blur) but left
# that mismatch in place, so on real NPU hardware --verify would go from
# "crashes" to "runs and reports the blur output as wrong" (it doesn't
# match an edge map, because it isn't one).
#
# blur_pipeline.py imports aie.iron (the real NPU/MLIR-AIE toolchain) at
# module level for the @iron.jit design, so it can't be imported on a host
# without that toolchain (this test runner included) unless those names
# exist. The stand-ins below only need to satisfy import-time references
# (the jit decorator, and names used directly as type annotations); they
# are never called, because these tests only exercise the plain-numpy
# _..._ref() helpers, never the @iron.jit design itself or _run_and_verify.
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "blur_pipeline.py")


def _install_aie_stubs():
    if "aie.iron" in sys.modules:
        return

    class _Subscriptable:
        """Stands in for CompileTime so `CompileTime[int]` evaluates fine
        as a bare annotation expression at function-definition time."""

        def __getitem__(self, item):
            return self

    def _identity_jit(*_args, **_kwargs):
        def _decorator(fn):
            return fn

        return _decorator

    aie = types.ModuleType("aie")
    aie_iron = types.ModuleType("aie.iron")
    aie_iron.jit = _identity_jit
    aie_iron.Buffer = object
    aie_iron.CompileTime = _Subscriptable()
    aie_iron.In = object()
    aie_iron.Out = object()
    aie_iron.ObjectFifo = object
    aie_iron.Program = object
    aie_iron.Runtime = object
    aie_iron.Worker = object
    aie_iron.kernels = types.SimpleNamespace(
        rgba2gray=lambda **kw: None,
        filter2d=lambda **kw: None,
        threshold=lambda **kw: None,
        gray2rgba=lambda **kw: None,
        add_weighted=lambda **kw: None,
    )
    aie_iron.get_current_device = lambda: None

    aie_iron_controlflow = types.ModuleType("aie.iron.controlflow")
    aie_iron_controlflow.range_ = range

    aie_utils = types.ModuleType("aie.utils")
    aie_utils_hostruntime = types.ModuleType("aie.utils.hostruntime")
    aie_utils_hostruntime_argparse = types.ModuleType("aie.utils.hostruntime.argparse")
    aie_utils_hostruntime_argparse.device_from_args = lambda *a, **kw: None
    aie_utils_hostruntime_argparse.add_compile_args = lambda *a, **kw: None
    aie_utils_hostruntime_cli = types.ModuleType("aie.utils.hostruntime.cli")
    aie_utils_hostruntime_cli.run_design_cli = lambda *a, **kw: None
    aie_utils_verify = types.ModuleType("aie.utils.verify")
    aie_utils_verify.assert_pass = lambda *a, **kw: None

    aie.iron = aie_iron
    aie.utils = aie_utils
    aie_utils.hostruntime = aie_utils_hostruntime
    aie_utils_hostruntime.argparse = aie_utils_hostruntime_argparse
    aie_utils_hostruntime.cli = aie_utils_hostruntime_cli
    aie_utils.verify = aie_utils_verify

    for name, mod in (
        ("aie", aie),
        ("aie.iron", aie_iron),
        ("aie.iron.controlflow", aie_iron_controlflow),
        ("aie.utils", aie_utils),
        ("aie.utils.hostruntime", aie_utils_hostruntime),
        ("aie.utils.hostruntime.argparse", aie_utils_hostruntime_argparse),
        ("aie.utils.hostruntime.cli", aie_utils_hostruntime_cli),
        ("aie.utils.verify", aie_utils_verify),
    ):
        sys.modules[name] = mod


_install_aie_stubs()
sys.path.insert(0, HERE)
import blur_pipeline as bp  # noqa: E402


def test_run_and_verify_uses_blur_ref_not_edge_detect_ref():
    """AST guard mirroring test_blur_pipeline_cli_symbol.py's design-symbol
    check, but for the golden-reference symbol: _run_and_verify() must
    compare against _blur_ref(), never _edge_detect_ref()."""
    import ast

    tree = ast.parse(open(SRC, encoding="utf-8").read())
    verify_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_and_verify"
    )
    called = {
        sub.func.id
        for sub in ast.walk(verify_fn)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }
    assert "_blur_ref" in called, "_run_and_verify must call _blur_ref()"
    assert "_edge_detect_ref" not in called, (
        "_run_and_verify still compares the blur design's output against "
        "the unrelated Laplacian edge-detect reference"
    )


def test_gaussian_blur3x3_ref_impulse_response_matches_kernel_weights():
    """A single bright pixel in an otherwise-black 5x5 image, run through
    the 3x3 unity-gain kernel [[1,2,1],[2,4,2],[1,2,1]]/16, must produce
    exactly those weights (scaled by 255, rounded) centered on the impulse
    -- pins down both the kernel values and the normalization shift."""
    gray = np.zeros((5, 5), dtype=np.uint8)
    gray[2, 2] = 255
    out = bp._gaussian_blur3x3_ref(gray, 5, 5)

    expected = np.array(
        [
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1],
        ],
        dtype=np.float64,
    ) * (255.0 / 16.0)
    expected = np.round(expected).astype(np.uint8)

    np.testing.assert_array_equal(out[1:4, 1:4], expected)
    # Everything outside the 3x3 footprint of the impulse stays exactly 0.
    mask = np.ones((5, 5), dtype=bool)
    mask[1:4, 1:4] = False
    assert np.all(out[mask] == 0)


def test_gaussian_blur3x3_ref_border_replicate_matches_interior_symmetry():
    """BORDER_REPLICATE means a corner pixel's 3x3 neighborhood duplicates
    the edge/corner, which for a uniform image must return that same value
    unchanged (the kernel is unity-gain, so blurring a flat field is a
    no-op everywhere, corners included)."""
    gray = np.full((4, 4), 200, dtype=np.uint8)
    out = bp._gaussian_blur3x3_ref(gray, 4, 4)
    np.testing.assert_array_equal(out, gray)


def test_blur_ref_smooths_a_checkerboard_like_the_hardware_smoke_test():
    """Mirrors test_blur.py's real-hardware smoke assertion (blurred row
    variance < 0.8x the sharp row variance) entirely in numpy, and confirms
    the alpha=1/beta=0 add_weighted stage really drops the original color
    input rather than blending it back in."""
    h, w = 16, 16
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    mask = (np.add.outer(np.arange(h), np.arange(w))) % 2 == 0
    rgba[mask] = [255, 255, 255, 255]
    flat = rgba.reshape(-1)

    out = bp._blur_ref(flat, h, w).reshape(h, w, 4)

    sharp_var = float(rgba[h // 2, :, 0].astype(np.float64).var())
    blur_var = float(out[h // 2, :, 0].astype(np.float64).var())
    assert blur_var < sharp_var * 0.8, (
        f"checkerboard not smoothed: sharp_var={sharp_var} blur_var={blur_var}"
    )
    # R == G == B and alpha stays 255 (gray2rgba output), confirming the
    # original per-channel color (all-white/all-black here, so this alone
    # wouldn't catch a beta!=0 bug, but the smoothing check above does).
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 0], out[..., 2])
    assert np.all(out[..., 3] == 255)


def test_blur_ref_differs_from_edge_detect_ref():
    """Sanity check that the two references are genuinely different
    pipelines on the same input, not an accidental alias."""
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 255, size=(8 * 8 * 4,), dtype=np.uint8)
    blur_out = bp._blur_ref(rgba, 8, 8)
    edge_out = bp._edge_detect_ref(rgba, 8, 8)
    assert not np.array_equal(blur_out, edge_out)


if __name__ == "__main__":
    test_run_and_verify_uses_blur_ref_not_edge_detect_ref()
    test_gaussian_blur3x3_ref_impulse_response_matches_kernel_weights()
    test_gaussian_blur3x3_ref_border_replicate_matches_interior_symmetry()
    test_blur_ref_smooths_a_checkerboard_like_the_hardware_smoke_test()
    test_blur_ref_differs_from_edge_detect_ref()
    print("OK: blur_pipeline golden reference matches the actual blur design")
