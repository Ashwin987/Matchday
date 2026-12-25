# Automatic checks

Every pull request, and every push to `main`, runs the tests that need no private match data (`run_tests.py`).

- `needs_data.txt`: tests that need the data, with the reason. Reported as **not run**.
- `partly.txt`: tests that run, but leave out some checks without the data. Counted apart from passed tests.
- `guards.txt`: the one-time guards. Never run here.

A new test runs automatically. If it needs data, add it to `needs_data.txt` with a reason, or the check fails.
A green check covers the code only. The full run on the computer with the data is still needed before a release.

To run it yourself: `python .github/checks/run_tests.py`
