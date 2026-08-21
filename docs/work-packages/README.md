# Rosetta Work Packages

Rosetta follows the WEPPpy `docs/work-packages` convention for multi-step
features, refactors, migrations, and other changes that require coordination.
The layout and review gates are intentionally aligned with the WEPPpy guide:

```text
YYYYMMDD_slug/
├── package.md
├── tracker.md
├── prompts/
│   ├── active/
│   └── completed/
├── notes/
└── artifacts/
```

Every package records scope, security triage, progress, validation, and
handoff information. Production behavior changes require both tests and an
independent code/correctness review before closure. Rosetta does not currently
have WEPPpy's `wctl` wrapper, so package-specific commands must use Rosetta's
available test tooling and record the exact commands and results.

The first package using this convention is
[Rosetta streaming](20260820_rosetta_streaming/package.md).
