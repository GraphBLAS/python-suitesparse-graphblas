"""Fail if libgraphblas in a manylinux wheel needs an OpenMP function newer than GCC 6's.

Usage: python check_libgomp.py WHEEL...  (needs readelf)

The wheels bundle their own libgomp, but the dynamic linker looks up each function in the
libraries loaded with RTLD_GLOBAL first.  `import torch` loads PyTorch's libgomp that way on
x86_64, so if it comes first, GraphBLAS uses PyTorch's libgomp.  That works if it has every
function that GraphBLAS needs.  If it lacks some, those come from the bundled libgomp and the
others from PyTorch's.  Neither runtime then knows the other's threads, so each thread can run
the whole of a loop that they should share, and results are silently wrong.

The libgomp in PyTorch 2.6 and older has the functions up to symbol versions GOMP_4.5 and OMP_4.5
(GCC 6), so GraphBLAS must not need newer ones.  It doesn't today, but a new GraphBLAS or compiler
could change that: for example, GCC 12 compiles `schedule(runtime)` to GOMP_5.0 functions.

This is about GCC's libgomp.  Intel's libiomp5 has these symbol versions too, but intel-openmp
2020.0.133 and older lack some GOMP_4.5 functions that GraphBLAS already needs, so loading one of
those with RTLD_GLOBAL first does give wrong results.
"""

import re
import subprocess
import sys
import tempfile
import zipfile

NEWEST = "4.5"


def openmp_functions(path):
    """{function: symbol version} for the OpenMP functions that an ELF file imports."""
    cmd = ["readelf", "--dyn-syms", "--wide", path]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout
    return dict(re.findall(r" UND (\w+)@(G?OMP_[\d.]+)", out))


def parse(version):
    return tuple(map(int, version.split(".")))


def check(wheel):
    with zipfile.ZipFile(wheel) as z, tempfile.TemporaryDirectory() as tmp:
        names = [n for n in z.namelist() if re.search(r"\.libs/libgraphblas[^/]*\.so", n)]
        if len(names) != 1:
            sys.exit(f"check_libgomp: expected one libgraphblas in {wheel}, found {names}")
        functions = openmp_functions(z.extract(names[0], tmp))
    if not functions:
        sys.exit(f"check_libgomp: {names[0]} in {wheel} imports no OpenMP functions")
    new = {
        function: version
        for function, version in sorted(functions.items())
        if parse(version.split("_")[1]) > parse(NEWEST)
    }
    if new:
        sys.exit(
            f"check_libgomp: {names[0]} in {wheel} needs OpenMP functions newer than {NEWEST}: "
            f"{new}.  With an older libgomp loaded globally (by PyTorch 2.6, say), "
            "results could be wrong"
        )
    print(f"check_libgomp: {wheel}: {len(functions)} OpenMP functions, none newer than {NEWEST}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python check_libgomp.py WHEEL...")
    for arg in sys.argv[1:]:
        check(arg)
