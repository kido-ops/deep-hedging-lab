"""Build the optional CPU extension using the pybind11 headers shipped with torch."""

import importlib.util
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / "src/dhlab/desk" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
include = Path(importlib.util.find_spec("torch").origin).parent / "include"
flags = (
    ["-bundle", "-undefined", "dynamic_lookup"]
    if sys.platform == "darwin"
    else ["-shared"]
)
subprocess.run(
    [
        *shlex.split(os.getenv("CXX", "c++")),
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-pthread",
        "-fvisibility=hidden",
        *flags,
        "-I" + str(include),
        "-I" + sysconfig.get_paths()["include"],
        str(root / "native/desk.cpp"),
        "-o",
        str(target),
    ],
    check=True,
)
print(target)
