# TimeGAN-KPi — repo map

Written 2026-11-22 (read-only pass). Fork of the NeurIPS 2019 TimeGAN reference code (Yoon, Jarrett, van der Schaar) plus two Virgo-authored WGAN-GP commits. Remote: `git@github.com:koohpi/TimeGAN-KPi.git`; working tree clean at the time of the pass.

## What it is

| Part | Files | Status |
|---|---|---|
| Upstream TimeGAN (TensorFlow 1.15) | `timegan.py`, `main_timegan.py`, `data_loading.py`, `utils.py`, `metrics/*.py`, `tutorial_timegan.ipynb`, `data/{stock,energy}_data.csv`, `requirements.txt` (tensorflow==1.15.0, protobuf 3.20.3), `license` | Unmodified upstream, last touched 2022 upstream; the files here are dated 2026-09-19 (checkout time). Python 3.13 venv `vrg/` cannot install TF 1.15, so this part is not runnable in the workspace environment. |
| `wgan.py` | WGAN module (Wasserstein loss + gradient penalty) | Virgo commit `c1ba641` 2026-07-30 |
| `scripts/wgan_gp_core.py`, `wgan_gp_train.py`, `wgan_gp_benchmark.py`, `wgan_artifacts.py` | PyTorch WGAN-GP critic with a TimeGAN-style GRU generator; `wgan_gp_train.py` is a self-contained Colab trainer with a resume/reset toggle that optionally imports `meta_rl.config` from a virgo-meta checkout (`VIRGO_META_ROOT`, default `/content/virgo-meta`) | Virgo commit `6304e59` 2026-08-14. Newest code in the repo. No commits since. |

Git history: 2 Virgo Dev commits on top of the upstream history. Last activity August 2026, so roughly three months idle.

Naming trap: the score is called the "TimeGAN D-score" everywhere downstream, but the algorithm is WGAN-GP; `virgo-meta/meta_rl/features/dscore_bridge.py` says so in its docstring.

## Who consumes it

Nothing imports this repo at runtime and nothing in the managed stack runs it. It is used on Colab, by hand, to train a critic whose output is a parquet of scores that virgo-meta reads.

| Link | Evidence |
|---|---|
| virgo-meta reads the critic output | `virgo-meta/meta_rl/features/dscore_bridge.py` (`resolve_dscore_path`, `latest_dscore`) looks for `D_scores_local.parquet` / `D_scores_train.parquet` under `DSCORE_DIR` (default `virgo-meta/data/gan_time`) and `wgan_runs/full_run/`; config at `virgo-meta/meta_rl/config.py:290-296` (`DSCORE_NEUTRAL` 0.5, anomaly threshold 0.30, low-position multiplier 0.5) |
| virgo-meta regenerates / trains | `virgo-meta/scripts/regenerate_dscores.py`, `virgo-meta/scripts/wgan_artifacts.py`, `virgo-meta/meta_rl/models/gan/trainer.py` (a second copy of the trainer logic inside virgo-meta) |
| VIRGO risk gate | `VIRGO/virgo/core/risk_gate.py:363-377`: primary black-swan check calls `dscore_bridge.latest_dscore()`; `D_score < 0.15` means black swan; falls back to other checks when absent |
| Docs only | VIRGO `docs/VIRGO_META_TRAINING_CONTRACT.md` and related, `AgenticVirgo/docs/00-INVENTORY.md`, `server/REPOSITORY_MAP.md:18,62`, `server/MIGRATION_DEBIAN.md`, `server/server/check_portability.py` |

## Current state of the output (important)

- `virgo-meta/data/gan_time/` (411 MB) holds `archive/` and `durable_checkpoints/` only. **No `D_scores_*.parquet` exists**, so the bridge resolves to the neutral score.
- The master plan confirms it: "The live WGAN critic score resolver found no score artifact. The old stock GANs remain archived because their walk-forward work did not [qualify]" (`review/MASTER_PLAN_2026-11-01.md:746-749`). The active analog/novelty model is the empirical nearest-neighbor tool at `virgo-meta/meta_rl/lab/generative/model.py`, which needs no GAN fit.
- The critic never entered the active learning plan; the nightly maintenance batch does not touch it, and `.backup-exclude` skips `virgo-meta/data/gan_time` as regenerable.

## Classification and recommendation (recommendation only)

- Role: research reference and training toolkit, not a service. Classified **KEEP as reference, low priority**.
- If revived: the entry point is `scripts/wgan_gp_train.py` on Colab -> copy the resulting `D_scores_local.parquet` into `virgo-meta/data/gan_time/` -> `dscore_bridge` calibrates and date-aligns it. Any use as a feature or gate would have to pass the master plan's PIT and qualification gates (dated availability, funded comparison vs incumbent and cash); a risk score with no verified label sidecar currently has no authority (REPOSITORY_MAP.md:60-62).
- Cleanup candidates inside the repo: the upstream TF1 half (unrunnable on the current interpreter) and the duplicate trainer in `virgo-meta/meta_rl/models/gan/trainer.py`. Do not delete without checking the Colab workflow.
- Do not confuse with `archive.zip` (an S&P 500 CSV cache, see WORKSPACE_MAP.md) or `sgw_packet/` (the unrelated SGW rank-model Colab bundle).
