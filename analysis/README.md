# analysis/: one file per question, grouped by role

Each script states its question, its rule (written before its first run) and its command in its docstring;
`--help` lists its options. Results: [`docs/RESULTS.md`](../docs/RESULTS.md). **Start with**
[`reproduce/`](reproduce/README.md), one command per finding.

| Folder | Files |
|---|---|
| [`reproduce/`](reproduce/README.md) | the main findings, their figures and the diagrams of the model |
| `representation/` | the learned members of the model: `inputs` (trial windows), `align` and `fusion` (contrastive alignment, inspired by CLIP), `pretrain` and `pretrain_seeds` (training on several seeds), `jepa` (predictive member), `heart_raw`, `heart_encoder`, `body_encoders` (frozen HuBERT-ECG and Mantis), `blend`, `ranking`, and `stack` (the score of the delivered model and of each member) |
| `measures/` | `decode` (per-trial measures, every leak closed, the video reference 0.697), `multimodal`, `extras`, `respiration` (controls of H1 and H3), `threshold` (the session shift) |
| `hypotheses/` | `confirm` (H1 to H3, run once), `faced` (replication on FACED), `multiplicity` (every test, Holm), `coupling_personal` and `coupling_equivalence` (does brain-heart coupling carry the person's part?) |
| `readout/` | `ceiling` (how much of a rating is predictable), `components` (clip's part or person's part), `readability` (a stable trait?), `crowd` (how many bodies rate a clip), `levels` (video or person level) |
| `config/` | the frozen split, settings and cleaning subset, fixed before any result (do not edit) |

Modules import each other by bare name (`import stack`): a script puts `analysis/` on `sys.path`, then
`import analysis_paths` adds every role folder.

Closed questions, work notes and the scripts of tests not kept were removed on 28 November 2026; they are
at the git tag `archive-2026-11-28`, where every `analysis/archive/...` or `analysis/experiments/...` path
cited in a docstring or in `docs/RESULTS.md` still exists (`git checkout archive-2026-11-28 -- analysis/archive`).
