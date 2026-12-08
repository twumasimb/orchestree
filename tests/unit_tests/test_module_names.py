"""No module in the package may share a name with a standard-library module.

Python puts a script's own folder first on sys.path. With types.py and
logging.py in src/orchestree/, running anything from that folder broke
`import json` (json imports re, re imports enum, enum imports types).
"""
import subprocess
import sys
from pathlib import Path

import orchestree

PACKAGE = Path(orchestree.__file__).parent


def test_no_module_shadows_the_standard_library():
    clashes = sorted(str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob("*.py")
                     if p.stem in sys.stdlib_module_names)
    assert clashes == []


def test_no_subpackage_shadows_the_standard_library():
    # A folder is importable by name too (a regular or a namespace package),
    # so planning/email/ would hide the stdlib email the same way.
    clashes = sorted(str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob("*")
                     if p.is_dir() and p.name != "__pycache__"
                     and p.name in sys.stdlib_module_names)
    assert clashes == []


def test_stdlib_imports_work_from_inside_the_package_folder():
    out = subprocess.run([sys.executable, "-c", "import json, logging, types; print('ok')"],
                         cwd=PACKAGE, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
