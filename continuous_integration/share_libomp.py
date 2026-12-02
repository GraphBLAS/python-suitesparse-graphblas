"""Make the libomp in a delocated macOS wheel shareable: link it as @rpath/libomp.dylib.

Usage: python share_libomp.py WHEEL_OR_DIRECTORY  (a directory must hold exactly one wheel)

It runs after delocate-wheel (see CIBW_REPAIR_WHEEL_COMMAND_MACOS in wheels.yml).  delocate
copies libomp into suitesparse_graphblas/.dylibs/, gives the copy an install name of its own
(/DLC/suitesparse_graphblas/.dylibs/libomp.dylib) and links libgraphblas to it by path.  A
process that already has an LLVM OpenMP runtime (conda-forge's OpenBLAS, numba's omp layer)
then gets a second one, and libomp aborts with "OMP: Error #15" (with KMP_DUPLICATE_LIB_OK=TRUE,
the two deadlock).  Loading the copy privately can't avoid that: libomp registers itself per
process whatever its file or install name, and dyld binds both copies' weak symbols to the one
loaded first.

conda-forge's libomp has the install name @rpath/libomp.dylib, which is also what numba's omp
layer and conda-forge's OpenBLAS link, and dyld resolves @rpath/libomp.dylib to an already-loaded
image with that install name before it searches LC_RPATHs.  So the copy gets that install name,
and libgraphblas links @rpath/libomp.dylib with an LC_RPATH that reaches the copy: GraphBLAS
uses a libomp that is already loaded, or else loads the copy, which libraries loaded later then
share.  One runtime either way.  The file stays where it is: python-graphblas looks for it there.

An @rpath/libomp.dylib loaded before GraphBLAS must be LLVM 19 or newer, which has
__kmpc_dispatch_deinit; otherwise importing suitesparse_graphblas fails with "Symbol not found".
"""

import os
import re
import subprocess
import sys
from pathlib import Path

from delocate.wheeltools import InWheelCtx

OMP = Path("suitesparse_graphblas/.dylibs/libomp.dylib")
SHARED = "@rpath/libomp.dylib"
# libomp, libiomp5, libgomp: a wheel holding any other one isn't the layout this script knows
OPENMP = re.compile(r"lib[gi]?omp[\d.]")
LINKS = {
    "LC_LOAD_DYLIB",
    "LC_LOAD_WEAK_DYLIB",
    "LC_LOAD_UPWARD_DYLIB",
    "LC_LAZY_LOAD_DYLIB",
    "LC_REEXPORT_DYLIB",
}


def fail(message):
    sys.exit(f"share_libomp: {message}")


def run(*args):
    # otool, install_name_tool and codesign come from PATH, as they do for delocate
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode:
        fail(f"{' '.join(map(str, args))} failed:\n{proc.stderr}")
    return proc.stdout


def load_commands(path):
    """[(command, install name or rpath)] for the load commands of a Mach-O file."""
    pattern = r"cmd (LC_\w+)\n +cmdsize \d+\n +(?:name|path) (.*) \(offset \d+\)"
    return re.findall(pattern, run("otool", "-l", path))


def install_ids(path):
    return [name for cmd, name in load_commands(path) if cmd == "LC_ID_DYLIB"]


def rpaths(path):
    # conda-forge's libraries have "@loader_path/", which is the same as "@loader_path"
    return [name.rstrip("/") for cmd, name in load_commands(path) if cmd == "LC_RPATH"]


def machos():
    # InWheelCtx has changed into the unpacked wheel, so paths are relative to its root
    return sorted(p for p in Path().rglob("*") if p.suffix in {".so", ".dylib"} and p.is_file())


def omp_users():
    """{Mach-O file: its links to OpenMP runtimes}, for the files that have any."""
    users = {}
    for path in machos():
        links = [n for c, n in load_commands(path) if c in LINKS and OPENMP.match(n.split("/")[-1])]
        if links:
            users[path] = links
    return users


def rpath_to_omp(path):
    rel = os.path.relpath(OMP.parent, path.parent)
    return "@loader_path" if rel == "." else f"@loader_path/{rel}"


def share():
    """Link the bundled libomp as @rpath/libomp.dylib in the unpacked wheel; return what changed."""
    if not OMP.is_file():
        fail(f"no {OMP} in the wheel; did delocate bundle libomp?")
    others = [p for p in machos() if OPENMP.match(p.name) and p != OMP]
    if others:
        fail(f"OpenMP runtimes other than {OMP} in the wheel: {others}")
    changed = []
    if install_ids(OMP) != [SHARED]:
        run("install_name_tool", "-id", SHARED, OMP)
        changed.append(OMP)
    for path, links in omp_users().items():
        args = []
        for link in links:
            if link == SHARED:
                continue
            # delocate links the copy relative to the file that uses it
            target = link.removeprefix("@loader_path/")
            if target == link or Path(os.path.normpath(path.parent / target)) != OMP:
                fail(f"{path} links {link}, which is not {OMP}")
            args += ["-change", link, SHARED]
        if rpath_to_omp(path) not in rpaths(path):
            args += ["-add_rpath", rpath_to_omp(path)]
        if args:
            run("install_name_tool", *args, path)
            changed.append(path)
    for path in changed:
        # install_name_tool invalidates the signature, and arm64 won't load unsigned code
        run("codesign", "--force", "--sign", "-", path)
    return changed


def check():
    """Fail unless the unpacked wheel shares libomp as intended; return the files that link it."""
    if install_ids(OMP) != [SHARED]:
        fail(f"{OMP} has install name {install_ids(OMP)}, not {SHARED}")
    users = omp_users()
    if not users:
        fail(f"nothing in the wheel links {OMP}")
    for path, links in users.items():
        if links != [SHARED]:
            fail(f"{path} links {links}, not [{SHARED!r}]")
        found = rpaths(path)
        if rpath_to_omp(path) not in found:
            fail(f"{path} has rpaths {found}, without {rpath_to_omp(path)}")
        # dyld searches them in order, so one outside the wheel could find another libomp first
        outside = [r for r in found if r != "@loader_path" and not r.startswith("@loader_path/")]
        if outside:
            fail(f"{path} has rpaths outside the wheel: {outside}")
    for path in machos():
        # x86_64 linkers don't sign, and unsigned code runs there; code with a bad signature doesn't
        proc = subprocess.run(["codesign", "--verify", path], capture_output=True, text=True)
        if proc.returncode and "code object is not signed at all" not in proc.stderr:
            fail(f"bad signature: {proc.stderr}")
    return sorted(users)


def main(arg):
    wheel = Path(arg)
    if wheel.is_dir():
        wheels = sorted(wheel.glob("*.whl"))
        if len(wheels) != 1:
            fail(f"expected one wheel in {arg}, found {[w.name for w in wheels]}")
        [wheel] = wheels
    wheel = wheel.resolve()  # InWheelCtx changes directory
    with InWheelCtx(wheel) as ctx:
        changed = share()
        users = check()
        if changed:
            # Write the wheel (with a new RECORD) on leaving the block; on an error, don't
            ctx.out_wheel = str(wheel)
    print(
        f"share_libomp: {wheel.name}: {', '.join(map(str, users))} link {SHARED}; "
        f"changed: {', '.join(map(str, changed)) or 'nothing'}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        fail("usage: python share_libomp.py WHEEL_OR_DIRECTORY")
    main(sys.argv[1])
