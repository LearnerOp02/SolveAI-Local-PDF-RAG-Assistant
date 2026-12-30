# Security

SolveAI is made to run on your own computer. It has no user accounts, so do
not expose it to a network or the internet.

## Known advisories without a fix

Checked in December 2026 against the OSV database. Each package is at its
latest release.

| Package | Advisories | Why the risk is accepted for local use |
|---|---|---|
| `chromadb` 1.5.9 | 4 | SolveAI uses it inside its own process and never starts its server |
| `orjson` 3.13.0 | 4 | Loaded by ChromaDB; no calls to it were seen during startup, chat, adding, listing or deleting |
| `pillow` 13.0.0 | 1 | Concerns `ImageMath`, which was not loaded |

These are observations from testing, not a guarantee. Dependabot checks
weekly for new releases; upgrade these packages when fixes appear.

## Reporting a problem

Open an issue on GitHub. Do not include private documents.
