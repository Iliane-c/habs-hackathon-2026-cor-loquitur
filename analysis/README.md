# analysis/: one file per question

Each script gives its question, its rule (written before its first run) and its command in its docstring.
Start with [`reproduce/`](reproduce/README.md); results in [`docs/RESULTS.md`](../docs/RESULTS.md).

| Folder | Content |
|---|---|
| [`reproduce/`](reproduce/README.md) | the main findings, their figures, the model diagrams |
| `hypotheses/` | `confirm` (H1 to H3, run once), `faced` (replication) |
| `representation/` | the learned members: `fusion`, `jepa`, `flow`, `body_encoders`; `pretrain_seeds` (seed files), `stack` (scores) |
| `measures/` | `decode` (per-trial measures, video reference), controls of H1 and H3, `threshold` (session shift) |
| `readout/` | `ceiling`, `components` (clip's or person's part), `readability` |
| `config/` | the frozen split and settings (do not edit) |

Scripts import each other by bare name after `import analysis_paths`. Removed work is at the git tags
`archive-2026-11-28` and `archive-2026-11-29`.
