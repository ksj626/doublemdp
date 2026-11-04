# Tests

Use `python -m doublemdp test` for core regression checks, `--suite agents` for
numerical agent checks, or `--suite all` for everything. The command selects the
correct conda runtime automatically. Test groups and their purpose are documented
in [architecture.md](../docs/architecture.md#tests-by-responsibility).

Add a test when it protects observable behavior or a scientific invariant.
Prefer resume equivalence, numerical parity, genuine outputs, and negative cases
such as crossing a terminal boundary. Do not duplicate implementation assertions
or add tests that only check a filename or count of source-code lines.
