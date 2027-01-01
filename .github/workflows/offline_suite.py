"""Run offline tests concurrently, keeping each module's fixtures together."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("native", "intel", "other")


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def group(test):
    # Native compilation and Intel simulation dominate the hosted timing logs.
    module = type(test).__module__
    for name in ("native", "intel"):
        if module.startswith(f"test_{name}_"):
            return name
    return "other"


def worker(name, strict):
    sys.path.insert(0, str(ROOT))
    loader = unittest.TestLoader()
    tests = loader.discover(str(ROOT / "tests"))
    if loader.errors or not tests.countTestCases():
        raise RuntimeError(f"Offline discovery failed: {loader.errors}")
    suite = unittest.TestSuite(test for test in cases(tests) if group(test) == name)
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"{name}: {result.testsRun}/{expected} tests, {len(result.skipped)} skipped")
    return expected > 0 and result.testsRun == expected and result.wasSuccessful() and not (
        strict and result.skipped)


def launch(name):
    return subprocess.run([sys.executable, __file__, *sys.argv[1:], "--group", name],
                          cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    if args.group:
        sys.exit(not worker(args.group, args.strict))
    with ThreadPoolExecutor(max_workers=len(GROUPS)) as pool:
        statuses = list(pool.map(launch, GROUPS))
    sys.exit(any(statuses))
