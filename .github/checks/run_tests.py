"""Run the tests that need no private data, and say plainly which tests did not run.

    python .github/checks/run_tests.py

Lists (one entry a line, tab, then the reason):
  guards.txt       one-time test guards. Never run here, with or without data.
  needs_data.txt   tests that need the private data folders. Not run; reported as not run. An entry is a test id, a test
                   function (covers all its parameters) or a whole file that cannot even be loaded without data.
  partly.txt       tests that pass here but skip some of their checks without the data. Run, but counted apart from "passed".

The run fails if a test fails, if a test skips itself without being listed, if a guard id no longer exists (it may have been
renamed and would then run), or if nothing passed. A new test therefore runs by default and cannot be missed silently.
"""
import ast
import os
import sys
from pathlib import Path

# One thread per maths library: with more, several small model fits on a shared machine take minutes instead of seconds.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(name: str) -> dict[str, str]:
    rows = [ln.split("\t", 1) for ln in (HERE / name).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    bad = [r[0] for r in rows if len(r) != 2 or not r[1].strip()]
    if bad:
        raise SystemExit(f"{name}: no reason given for {bad[:3]}")
    if len({r[0] for r in rows}) != len(rows):
        raise SystemExit(f"{name}: an entry is listed twice")
    return {k: v.strip() for k, v in rows}


def entry(nodeid: str, table: dict) -> str | None:
    """The entry that covers this test: its own id, or its function without the parameters."""
    return next((k for k in (nodeid, nodeid.split("[")[0]) if k in table), None)


class Checks:
    def __init__(self, guards: dict, needs: dict, partly: dict):
        self.guards, self.needs, self.partly = guards, needs, partly
        self.files = {k for k in needs if "::" not in k}
        self.not_run, self.guarded, self.passed, self.partial, self.failed, self.skipped = {}, [], [], [], [], {}
        self.used = set(self.files)

    def pytest_ignore_collect(self, collection_path):
        return True if collection_path.is_file() and collection_path.resolve().relative_to(ROOT).as_posix() in self.files else None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        keep = []
        for it in items:
            if entry(it.nodeid, self.guards):
                self.guarded.append(it.nodeid)
            elif k := entry(it.nodeid, self.needs):
                self.used.add(k)
                self.not_run[it.nodeid] = self.needs[k]
            else:
                keep.append(it)
        lost = set(self.guards) - {entry(n, self.guards) for n in self.guarded}
        if lost:
            raise pytest.UsageError(f"guard ids not found, so nothing was run: {sorted(lost)}")
        config.hook.pytest_deselected(items=[i for i in items if i not in keep])
        items[:] = keep

    def pytest_runtest_logreport(self, report):
        if report.failed:
            if report.nodeid not in self.failed:
                self.failed.append(report.nodeid)
        elif report.skipped:
            self.skipped[report.nodeid] = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        elif report.when == "call":
            (self.partial if entry(report.nodeid, self.partly) else self.passed).append(report.nodeid)


def functions(path: str) -> int:
    return sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in ast.parse((ROOT / path).read_text(encoding="utf-8")).body)


def summary(c: Checks, ok: bool) -> str:
    in_files = sum(functions(f) for f in c.files)
    out = ["## Tests without private data: " + ("OK" if ok else "FAILED"), "",
           "| Result | Tests |", "|---|---|",
           f"| Passed | {len(c.passed)} |",
           f"| Partly checked (the part that needs data was not) | {len(c.partial)} |",
           f"| Failed | {len(c.failed)} |",
           f"| Skipped without being listed | {len(c.skipped)} |",
           f"| **Not run**: needs the private data | {len(c.not_run)} |",
           f"| **Not run**: in {len(c.files)} files that need the data to load | {in_files} test functions |",
           f"| **Not run**: one-time guards, never run here | {len(c.guarded)} |", "",
           "This does not replace the full run on the computer that holds the data."]
    for title, rows in (("Failed", c.failed), ("Skipped without being listed", [f"{k}: {v}" for k, v in c.skipped.items()]),
                        ("Listed but not found; remove from needs_data.txt", sorted(set(c.needs) - c.used))):
        if rows:
            out += ["", f"### {title}", *[f"- `{r}`" for r in rows]]
    out += ["", "<details><summary>Every test that was not run</summary>", ""]
    out += [f"- `{k}`: {v}" for k, v in sorted({**c.not_run, **{f: c.needs[f] for f in c.files}, **{g: "one-time guard" for g in c.guarded}}.items())]
    return "\n".join(out + ["", "</details>", ""])


def main() -> int:
    os.chdir(ROOT)
    c = Checks(read("guards.txt"), read("needs_data.txt"), read("partly.txt"))
    missing = [f for f in c.files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"needs_data.txt names files that do not exist: {missing}")
    code = pytest.main(["-q", "tests", "-p", "no:cacheprovider"], plugins=[c])
    ok = code == pytest.ExitCode.OK and not c.skipped and bool(c.passed)
    text = summary(c, ok)
    print("\n" + text.split("<details>")[0])
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
