import importlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import suitesparse_graphblas
from suitesparse_graphblas import (
    bool_types,
    check_status,
    complex_types,
    ffi,
    grb_types,
    integer_types,
    lib,
    libget,
    matrix,
    real_types,
    signed_integer_types,
    supports_complex,
    unsigned_integer_types,
    vararg,
)
from suitesparse_graphblas.api import grb_type


def test_matrix_existence():
    assert hasattr(lib, "GrB_Matrix_new")


def test_version():
    # Example dev version: 9.4.5.0+2.g5590dba8.dirty
    # Example reslease version: 9.4.5.0
    version = suitesparse_graphblas.__version__
    version = [int(x) for x in version.split("+")[0].split(".")]
    assert version > [9, 4, 4, 0]


@pytest.mark.skipif(
    sys.platform == "emscripten", reason="WebAssembly (Pyodide) has no threads, so no OpenMP"
)
def test_openmp():
    # GraphBLAS only warns at configure time when OpenMP is missing and still
    # builds a working, but serial, library, so a serial build is invisible
    # from the outside: conda-forge's graphblas 10.5.0 shipped that way on
    # osx-arm64. Wheels build GraphBLAS from source in suitesparse.sh, where
    # macOS has to point CMake at libomp by hand, so the same slip
    # is possible here.
    val_ptr = ffi.new("int32_t*")
    info = lib.GrB_Global_get_INT32(lib.GrB_GLOBAL, val_ptr, lib.GxB_LIBRARY_OPENMP)
    assert info == lib.GrB_SUCCESS
    assert val_ptr[0], "libgraphblas was built without OpenMP"


# Optionally load a libomp first, as another package would, use GraphBLAS in parallel, then ask
# dyld for @rpath/libomp.dylib, as a library loaded later would.  Print the file that request got
# (or why it failed) and the libomp images in the process.
_SHARED_LIBOMP_SCRIPT = textwrap.dedent("""
    import ctypes
    import json
    import os
    import sys

    if sys.argv[1]:
        ctypes.CDLL(sys.argv[1])

    import numpy as np

    import suitesparse_graphblas as ssgb
    from suitesparse_graphblas import lib, vector

    ssgb.initialize()
    n = 2**20
    v = vector.vector_new(lib.GrB_INT64, n)
    # A permutation, so the build sorts n indices, in parallel
    indices = np.arange(n, dtype=np.uint64) * 7919 % n
    vector.vector_build_int64(v, indices, np.ones(n, np.int64), n, lib.GrB_PLUS_INT64)
    assert vector.vector_nvals(v) == n


    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("fname", ctypes.c_char_p),
            ("fbase", ctypes.c_void_p),
            ("sname", ctypes.c_char_p),
            ("saddr", ctypes.c_void_p),
        ]


    libc = ctypes.CDLL(None)
    libc.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    try:
        later = ctypes.CDLL("@rpath/libomp.dylib")
    except OSError as exc:
        later = str(exc)
    else:
        info = DlInfo()
        address = ctypes.cast(later.omp_get_max_threads, ctypes.c_void_p)
        assert libc.dladdr(address, ctypes.byref(info))
        later = os.fsdecode(info.fname)
    libc._dyld_image_count.restype = ctypes.c_uint32
    libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    libc._dyld_get_image_name.restype = ctypes.c_char_p
    images = map(libc._dyld_get_image_name, range(libc._dyld_image_count()))
    images = [os.fsdecode(p) for p in images if os.path.basename(p) == b"libomp.dylib"]
    print(json.dumps({"images": images, "later": later}))
    """)

# GraphBLAS's libomp: in the macOS wheels, the one they bundle; with conda-forge's GraphBLAS on
# macOS, llvm-openmp's
_bundled_libomp = Path(suitesparse_graphblas.__file__).parent / ".dylibs" / "libomp.dylib"
_conda_libomp = Path(sys.prefix) / "lib" / "libomp.dylib"
_has_conda_graphblas = any(Path(sys.prefix).glob("conda-meta/graphblas-[0-9]*.json"))


@pytest.mark.skipif(
    not _bundled_libomp.exists() and not (sys.platform == "darwin" and _has_conda_graphblas),
    reason="only for the macOS wheels, or macOS with conda-forge's GraphBLAS",
)
@pytest.mark.parametrize("first", ["other", "graphblas"])
def test_libomp_is_shared(first, tmp_path):
    # Two LLVM OpenMP runtimes in one process abort ("OMP: Error #15") or deadlock, so the
    # wheels link the libomp they bundle as @rpath/libomp.dylib, the install name of the one
    # that conda-forge's OpenBLAS and numba load (see continuous_integration/share_libomp.py).
    # dyld then gives every library that links @rpath/libomp.dylib the one loaded first: a libomp
    # already loaded when GraphBLAS loads (here a copy of GraphBLAS's stands in for it), or else
    # GraphBLAS's own, also for libraries loaded later (here a dlopen stands in for them).
    # With conda-forge's GraphBLAS, `other` checks that conda-forge still uses that install name
    # (`graphblas` passes either way: the rpath of conda's Python finds the file).
    preload = expected = ""
    if first == "other":
        preload = expected = tmp_path / "libomp.dylib"
        libomp = _bundled_libomp if _bundled_libomp.exists() else _conda_libomp
        shutil.copyfile(libomp, expected)
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", _SHARED_LIBOMP_SCRIPT, str(preload)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.splitlines()[-1])
    images, later = result["images"], result["later"]
    assert len(images) == 1, result
    # With nothing preloaded, the libomp is usually GraphBLAS's, but NumPy may have loaded
    # another first (conda-forge's does, through OpenBLAS), which GraphBLAS then shares
    expected = expected or images[0]
    assert os.path.samefile(images[0], expected), result
    assert os.path.exists(later) and os.path.samefile(later, expected), result


def test_old_libomp_error():
    # What dyld said when conda-forge's llvm-openmp 18.1.8 was loaded first (paths shortened)
    dyld = (
        "dlopen(/sp/suitesparse_graphblas/_graphblas.abi3.so, 0x0002): "
        "Symbol not found: ___kmpc_dispatch_deinit\n"
        "  Referenced from: <FF03AFD8-B9B0-3020-982E-F13EB1240114> "
        "/sp/suitesparse_graphblas/.dylibs/libgraphblas.10.5.2.dylib\n"
        "  Expected in:     <6D0D0290-7DDA-3EB4-965D-E9009788F2B9> /env/lib/libomp.dylib"
    )
    error = suitesparse_graphblas._old_libomp_error(ImportError(dyld))
    assert isinstance(error, ImportError)
    assert "older than LLVM 19 (/env/lib/libomp.dylib), which lacks __kmpc_dispatch_deinit" in (
        str(error)
    )
    assert "llvm-openmp>=19" in str(error)
    assert suitesparse_graphblas._old_libomp_error(ImportError("No module named 'cffi'")) is None


def test_libgraphblas_version_matches_the_loaded_library():
    """The GraphBLAS this extension was compiled against must be the one it loads.

    ``libgraphblas_version`` reads cffi ``#define`` constants, which are
    resolved when the C extension is compiled against a particular
    GraphBLAS.h. The values below come from the shared library actually loaded
    at runtime. When those disagree, every cffi call is reading a struct laid
    out by a different build -- a mismatch that surfaces later as an
    unexplained ``GrB_OUT_OF_MEMORY`` or a crash, never as an import error.
    """
    val_ptr = ffi.new("int32_t*")
    runtime = []
    for field in (
        lib.GrB_LIBRARY_VER_MAJOR,
        lib.GrB_LIBRARY_VER_MINOR,
        lib.GrB_LIBRARY_VER_PATCH,
    ):
        assert lib.GrB_Global_get_INT32(lib.GrB_GLOBAL, val_ptr, field) == lib.GrB_SUCCESS
        runtime.append(val_ptr[0])
    assert tuple(runtime) == suitesparse_graphblas.libgraphblas_version


def test_version_tracks_libgraphblas():
    """A released version's first three parts are the SuiteSparse:GraphBLAS version.

    That convention is what lets a caller infer the library version from the
    package version, and it only holds for a release: between releases the
    version reports the previous tag, which is why ``libgraphblas_version``
    exists and why anything gating on a library feature should read that
    instead. Skipped on a development build rather than asserted, since
    disagreeing there is the expected state, not a defect.
    """
    version = suitesparse_graphblas.__version__
    if "+" in version:
        pytest.skip(f"development build between releases: {version}")
    parts = tuple(int(x) for x in version.split(".")[:3])
    assert parts == suitesparse_graphblas.libgraphblas_version


def test_libget():
    assert libget("GrB_INP0") == lib.GrB_INP0
    assert libget("GrB_FP64") == lib.GrB_FP64
    # A GrB_ name that GraphBLAS has only as GxB_ falls back to it
    assert not hasattr(lib, "GrB_HYPER_SWITCH")
    assert libget("GrB_HYPER_SWITCH") == lib.GxB_HYPER_SWITCH
    assert not hasattr(lib, "GrB_FC64")
    if supports_complex():
        assert libget("GrB_FC64") == lib.GxB_FC64
    # If neither exists, the error names what was asked for
    with pytest.raises(AttributeError, match="GrB_NO_SUCH_NAME"):
        libget("GrB_NO_SUCH_NAME")


def _type_names(types):
    return {grb_type.grb_type_get_string(ffi.new("GrB_Type*", T), lib.GrB_NAME) for T in types}


def test_type_sets():
    assert _type_names(bool_types) == {"GrB_BOOL"}
    assert _type_names(signed_integer_types) == {"GrB_INT8", "GrB_INT16", "GrB_INT32", "GrB_INT64"}
    assert _type_names(unsigned_integer_types) == {
        "GrB_UINT8",
        "GrB_UINT16",
        "GrB_UINT32",
        "GrB_UINT64",
    }
    assert integer_types == signed_integer_types | unsigned_integer_types
    assert _type_names(real_types) == {"GrB_FP32", "GrB_FP64"}
    expected_complex = {"GxB_FC32", "GxB_FC64"} if supports_complex() else set()
    assert _type_names(complex_types) == expected_complex
    assert grb_types == bool_types | integer_types | real_types | complex_types
    assert len(grb_types) == 11 + len(complex_types)


_complex_functions = {
    "matrix": ["set", "get", "matrix_build", "matrix_extract_tuples"],
    "vector": ["set", "get", "vector_build", "vector_extract_tuples"],
    "scalar": ["set", "get"],
    "monoid": ["monoid_new", "monoid_terminal_new"],
    "iterator": ["iterator_get"],
}


@pytest.mark.parametrize("module", _complex_functions)
def test_complex_functions(module):
    # The functional API has its fc32 and fc64 functions only when the build has complex types
    mod = importlib.import_module(f"suitesparse_graphblas.api.{module}")
    names = {name for name in vars(mod) if name.endswith(("_fc32", "_fc64"))}
    expected = {f"{prefix}_{t}" for prefix in _complex_functions[module] for t in ["fc32", "fc64"]}
    assert names == (expected if supports_complex() else set())


# conda-forge's cffi links conda's libffi, and through it a variadic call on macOS arm64 loses
# its variadic arguments, with or without vararg: a double arrives as 0.0 and an int32 setting
# doesn't change (cffi 2.0.0, libffi 3.5.2).  PyPI's cffi links the system libffi and works.
_conda_on_osx_arm64 = (
    sys.platform == "darwin"
    and suitesparse_graphblas._is_osx_arm64
    and os.path.isdir(os.path.join(sys.prefix, "conda-meta"))
)


@pytest.mark.xfail(
    _conda_on_osx_arm64,
    reason="variadic calls lose their arguments with conda-forge's cffi on macOS arm64",
)
def test_vararg():
    # vararg makes a value safe to pass to a variadic GraphBLAS function on every
    # platform: double, int32, and pointer (for the getters)
    A = matrix.matrix_new(lib.GrB_FP64, 3, 3)
    check_status(
        A,
        lib.GxB_Matrix_Option_set(A[0], lib.GxB_HYPER_SWITCH, vararg(ffi.cast("double", 0.375))),
    )
    assert matrix.matrix_hyper_switch(A) == 0.375
    check_status(
        A,
        lib.GxB_Matrix_Option_set(
            A[0], lib.GxB_SPARSITY_CONTROL, vararg(ffi.cast("int32_t", lib.GxB_BITMAP))
        ),
    )
    assert matrix.matrix_sparsity_control(A) == lib.GxB_BITMAP
    hyper_switch = ffi.new("double*")
    check_status(A, lib.GxB_Matrix_Option_get(A[0], lib.GxB_HYPER_SWITCH, vararg(hyper_switch)))
    assert hyper_switch[0] == 0.375
    sparsity = ffi.new("int32_t*")
    check_status(A, lib.GxB_Matrix_Option_get(A[0], lib.GxB_SPARSITY_CONTROL, vararg(sparsity)))
    assert sparsity[0] == lib.GxB_BITMAP
