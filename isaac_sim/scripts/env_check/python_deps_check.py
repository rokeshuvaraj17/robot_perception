"""Report versions of the scientific packages the pipeline needs in the current interpreter.

Run in both environments:
    .venv/bin/python scripts/env_check/python_deps_check.py --role analysis
    ~/isaacsim/python.sh scripts/env_check/python_deps_check.py --role isaac
Exit code is non-zero if a package required for that role is missing.
"""

import argparse
import importlib
import platform
import sys

REQUIRED = {
    "analysis": ["numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest", "numba"],
    "isaac": ["numpy", "scipy", "yaml"],
}
OPTIONAL = ["numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest", "numba", "h5py"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=sorted(REQUIRED), required=True)
    args = ap.parse_args()
    print(f"role={args.role} python={platform.python_version()} exe={sys.executable}")
    missing = []
    for name in OPTIONAL:
        try:
            mod = importlib.import_module(name)
            print(f"  {name:<11} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 - report any import failure
            tag = "REQUIRED-MISSING" if name in REQUIRED[args.role] else "absent (optional)"
            print(f"  {name:<11} {tag}: {type(exc).__name__}")
            if name in REQUIRED[args.role]:
                missing.append(name)
    print("RESULT:", "PASS" if not missing else f"FAIL missing={missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
