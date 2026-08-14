#!/usr/bin/env python3
"""Self-contained Colab WGAN-GP trainer — resume/reset toggle, no repo imports."""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_META_ROOT = Path(os.getenv("VIRGO_META_ROOT", "/content/virgo-meta"))
if _META_ROOT.exists():
    sys.path.insert(0, str(_META_ROOT))

try:
    from meta_rl.config import get_config
    _WGAN_CFG = get_config().wgan
except Exception:
    _WGAN_CFG = None

# ── Config ──────────────────────────────────────────────────────────────────
LATENT_DIM = _WGAN_CFG.latent_dim if _WGAN_CFG else 24
HIDDEN_DIM = _WGAN_CFG.hidden_dim if _WGAN_CFG else 24
GENERATOR_LAYERS = _WGAN_CFG.generator_layers if _WGAN_CFG else 3
CRITIC_CHANNELS = tuple(_WGAN_CFG.critic_channels) if _WGAN_CFG else (64, 32)
CRITIC_KERNEL_SIZE = _WGAN_CFG.critic_kernel_size if _WGAN_CFG else 5
N_CRITIC = _WGAN_CFG.n_critic if _WGAN_CFG else 1
CRITIC_LR = _WGAN_CFG.critic_learning_rate if _WGAN_CFG else 5e-5
GEN_LR = _WGAN_CFG.generator_learning_rate if _WGAN_CFG else 1e-4
BETA_1 = _WGAN_CFG.beta_1 if _WGAN_CFG else 0.5
BETA_2 = _WGAN_CFG.beta_2 if _WGAN_CFG else 0.9
GP_LAMBDA = _WGAN_CFG.gp_lambda if _WGAN_CFG else 10.0
BATCH_SIZE = _WGAN_CFG.batch_size if _WGAN_CFG else 128
STEPS = _WGAN_CFG.steps if _WGAN_CFG else 25000
TRAIN_FRACTION = _WGAN_CFG.train_fraction if _WGAN_CFG else 0.8
SEED = 42

# ── Paths ───────────────────────────────────────────────────────────────────
DRIVE = Path("/content/drive/MyDrive/virgo")
GAN_TIME = DRIVE / "gan_time"
RUN_DIR = GAN_TIME / "wgan_runs" / "full_run"
LOCAL_CKPT = Path("/content/wgan_gp_local_checkpoints")
DURABLE_CKPT = RUN_DIR / "durable_checkpoints"


# ── Models ──────────────────────────────────────────────────────────────────
class Critic(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, CRITIC_CHANNELS[0], CRITIC_KERNEL_SIZE, padding=CRITIC_KERNEL_SIZE // 2),
            nn.ReLU(),
            nn.Conv1d(CRITIC_CHANNELS[0], CRITIC_CHANNELS[1], CRITIC_KERNEL_SIZE, padding=CRITIC_KERNEL_SIZE // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(CRITIC_CHANNELS[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 2, 1))


class Generator(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.gru = nn.GRU(LATENT_DIM, HIDDEN_DIM, num_layers=GENERATOR_LAYERS, batch_first=True)
        self.fc = nn.Linear(HIDDEN_DIM, n_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(z)
        return torch.sigmoid(self.fc(out))


# ── Loss helpers ─────────────────────────────────────────────────────────────
def gradient_penalty(critic, real, fake, config):
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, device=real.device)
    interp = alpha * real + (1.0 - alpha) * fake
    interp.requires_grad_(True)
    score = critic(interp)
    grads = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
    )[0]
    if grads is None:
        raise RuntimeError("None gradients in gradient_penalty")
    slopes = grads.reshape(B, -1).norm(2, dim=1)
    penalty = ((slopes - 1) ** 2).mean()
    return penalty


def critic_loss(critic, generator, real, noise, config):
    fake = generator(noise)
    d_real = critic(real).mean()
    d_fake = critic(fake).mean()
    gp = gradient_penalty(critic, real, fake.detach(), config)
    loss = d_fake - d_real + config["gp_lambda"] * gp
    metrics = {
        "loss": loss,
        "d_real": d_real.detach(),
        "d_fake": d_fake.detach(),
        "wasserstein_gap": (d_real - d_fake).detach(),
        "gp": gp.detach(),
    }
    return loss, metrics


def generator_loss(critic, generator, noise):
    fake = generator(noise)
    loss = -critic(fake).mean()
    return loss


# ── Data ─────────────────────────────────────────────────────────────────────
def load_data():
    from scripts.wgan_artifacts import validate_artifacts
    validation = validate_artifacts(GAN_TIME, require_manifest=True)
    windows = np.load(GAN_TIME / "market_windows.npy", allow_pickle=False).astype(np.float32)
    w_min = windows.min(axis=(0, 1), keepdims=True).astype(np.float32)
    w_max = windows.max(axis=(0, 1), keepdims=True).astype(np.float32)
    normalized = ((windows - w_min) / (w_max - w_min + 1e-8)).astype(np.float32)
    return normalized, w_min, w_max, validation


# ── Checkpointing ────────────────────────────────────────────────────────────
def save_checkpoint(path, step, critic, generator, d_opt, g_opt):
    torch.save(
        {
            "step": step,
            "critic": critic.state_dict(),
            "generator": generator.state_dict(),
            "d_optimizer": d_opt.state_dict(),
            "g_optimizer": g_opt.state_dict(),
        },
        path,
    )


def load_checkpoint(path, critic, generator, d_opt, g_opt, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    critic.load_state_dict(ckpt["critic"])
    generator.load_state_dict(ckpt["generator"])
    d_opt.load_state_dict(ckpt["d_optimizer"])
    g_opt.load_state_dict(ckpt["g_optimizer"])
    return int(ckpt.get("step", 0))


def find_latest_checkpoint():
    if not DURABLE_CKPT.exists():
        return None, None
    latest = DURABLE_CKPT / "LATEST.json"
    if not latest.exists():
        return None, None
    state = json.loads(latest.read_text())
    prefix = DURABLE_CKPT / state["directory"] / state["prefix"]
    if prefix.with_suffix(".pt").exists():
        return prefix.with_suffix(".pt"), state
    return None, None


# ── Reports ──────────────────────────────────────────────────────────────────
def generate_reports(
    critic,
    generator,
    data,
    train_values,
    holdout_values,
    train_count,
    eval_start,
    flat,
    validation,
    artifact_hash,
    config,
    step,
    started,
    device,
    w_min,
    w_max,
    dscore_out,
    model_dir=None,
):
    critic.eval()
    generator.eval()
    with torch.no_grad():
        train_scores = []
        for start in range(0, len(train_values), BATCH_SIZE):
            batch = torch.from_numpy(train_values[start : start + BATCH_SIZE]).to(device)
            train_scores.extend(critic(batch).squeeze(1).cpu().numpy().reshape(-1))
        holdout_scores = []
        for start in range(0, len(holdout_values), BATCH_SIZE):
            batch = torch.from_numpy(holdout_values[start : start + BATCH_SIZE]).to(device)
            holdout_scores.extend(critic(batch).squeeze(1).cpu().numpy().reshape(-1))
    train_scores = np.asarray(train_scores, dtype=np.float32)
    holdout_scores = np.asarray(holdout_scores, dtype=np.float32)

    q_low = _WGAN_CFG.calibration_low_quantile if _WGAN_CFG else 0.01
    q_high = _WGAN_CFG.calibration_high_quantile if _WGAN_CFG else 0.99
    raw_low = float(np.quantile(train_scores, q_low))
    raw_high = float(np.quantile(train_scores, q_high))
    if raw_high <= raw_low:
        raise ValueError("Training D_scores are degenerate; calibration is undefined")

    def normalize(raw):
        return np.clip((raw - raw_low) / (raw_high - raw_low), 0.0, 1.0).astype(np.float32)

    train_dates = pd.to_datetime(flat["end_date"].iloc[:train_count].to_numpy())[: len(train_scores)]
    holdout_dates = pd.to_datetime(flat["end_date"].iloc[eval_start:].to_numpy())[: len(holdout_scores)]

    pd.DataFrame({
        "date": train_dates,
        "D_score": normalize(train_scores),
        "d_score_raw": train_scores,
        "score_semantics": "normalized_with_raw_critic_score",
        "split": "train_in_sample",
    }).to_parquet(RUN_DIR / "D_scores_train.parquet", index=False)

    pd.DataFrame({
        "date": holdout_dates,
        "D_score": normalize(holdout_scores),
        "d_score_raw": holdout_scores,
        "score_semantics": "normalized_with_raw_critic_score",
        "split": "holdout_non_overlapping",
    }).to_parquet(RUN_DIR / "D_scores_holdout.parquet", index=False)

    consolidated = pd.concat([
        pd.DataFrame({
            "date": train_dates,
            "D_score": normalize(train_scores),
            "d_score_raw": train_scores,
            "split": "train_in_sample",
        }),
        pd.DataFrame({
            "date": holdout_dates,
            "D_score": normalize(holdout_scores),
            "d_score_raw": holdout_scores,
            "split": "holdout_non_overlapping",
        }),
    ], ignore_index=True).sort_values("date")
    consolidated["score_semantics"] = "normalized_with_raw_critic_score"
    dscore_out = Path(dscore_out)
    dscore_out.parent.mkdir(parents=True, exist_ok=True)
    consolidated.to_parquet(dscore_out, index=False)
    calibration = {
        "raw_q01": raw_low,
        "raw_q99": raw_high,
        "low_quantile": q_low,
        "high_quantile": q_high,
        "source": str(dscore_out),
        "score_semantics": "normalized_with_raw_critic_score",
    }
    dscore_out.with_name("dscore_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

    if model_dir:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(critic.state_dict(), model_dir / "critic.pt")
        torch.save(generator.state_dict(), model_dir / "generator.pt")

    report = {
        "kind": "wgan_gp_training",
        "framework": "pytorch",
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
        "artifact_validation": validation,
        "artifact_manifest_sha256": artifact_hash,
        "steps": step,
        "elapsed_seconds": time.time() - started,
        "seed": SEED,
        "config": config,
        "train_count": train_count,
        "holdout_start": eval_start,
        "holdout_purge_windows": data.shape[1] - 1,
        "score_semantics": "normalized_with_raw_critic_score",
        "dscore_output": str(dscore_out),
        "calibration": calibration,
        "normalization": {
            "w_min": w_min.reshape(-1).tolist(),
            "w_max": w_max.reshape(-1).tolist(),
        },
        "train_score_quantiles": {str(q): float(np.quantile(train_scores, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
        "holdout_score_quantiles": {str(q): float(np.quantile(holdout_scores, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
    }
    with (RUN_DIR / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    import argparse
    global DRIVE, GAN_TIME, RUN_DIR, LOCAL_CKPT, DURABLE_CKPT
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Start fresh, ignore existing checkpoints")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from checkpoint")
    parser.add_argument("--data-dir", default=None, help="Root GAN time data directory")
    parser.add_argument("--output-dir", default=None, help="Run output directory")
    parser.add_argument("--dscore-out", default=None, help="Consolidated normalized D_score parquet path")
    parser.add_argument("--model-dir", default=None, help="Optional deployable model output directory")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps for tests or short runs")
    args = parser.parse_args()

    if args.data_dir:
        GAN_TIME = Path(args.data_dir)
    else:
        GAN_TIME = Path("/content/drive/MyDrive/virgo/gan_time")
    if args.output_dir:
        RUN_DIR = Path(args.output_dir)
    else:
        RUN_DIR = GAN_TIME / "wgan_runs" / "full_run"
    DRIVE = GAN_TIME.parent
    LOCAL_CKPT = Path("/content/wgan_gp_local_checkpoints")
    DURABLE_CKPT = RUN_DIR / "durable_checkpoints"
    dscore_out = Path(args.dscore_out) if args.dscore_out else GAN_TIME / "D_scores_local.parquet"
    total_steps = args.steps if args.steps is not None else STEPS

    config = {
        "latent_dim": LATENT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "n_critic": N_CRITIC,
        "critic_lr": CRITIC_LR,
        "gen_lr": GEN_LR,
        "gp_lambda": GP_LAMBDA,
        "beta_1": BETA_1,
        "beta_2": BETA_2,
    }

    # Verify data
    print("[train] Validating artifacts...", flush=True)
    data, w_min, w_max, validation = load_data()
    n_windows, seq_len, n_features = data.shape
    train_count = int(n_windows * TRAIN_FRACTION)
    eval_start = train_count + seq_len - 1
    if eval_start >= n_windows:
        raise ValueError("Training split leaves no non-overlapping holdout windows")
    train_values = data[:train_count]
    holdout_values = data[eval_start:]
    flat = pd.read_parquet(GAN_TIME / "market_windows.parquet")
    artifact_hash = validation["sha256"]["market_windows.npy"]

    # Models
    critic = Critic(n_features)
    generator = Generator(n_features)
    d_opt = optim.Adam(critic.parameters(), lr=CRITIC_LR, betas=(BETA_1, BETA_2))
    g_opt = optim.Adam(generator.parameters(), lr=GEN_LR, betas=(BETA_1, BETA_2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic = critic.to(device)
    generator = generator.to(device)
    print(f"[train] Device: {device}", flush=True)

    # Warmup CUDA context
    if device.type == "cuda":
        x = torch.randn(1, 1, device="cuda")
        y = torch.randn(1, 1, device="cuda")
        torch.mm(x, y)
        torch.cuda.synchronize()
        print("[train] CUDA context initialized", flush=True)

    step = 0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_CKPT.mkdir(parents=True, exist_ok=True)
    DURABLE_CKPT.mkdir(parents=True, exist_ok=True)
    metrics_path = LOCAL_CKPT / "training_metrics.jsonl"

    # Check for completed run
    completed_report = RUN_DIR / "training_report.json"
    if completed_report.exists() and not args.reset:
        print(f"[train] Completed run found at {RUN_DIR}", flush=True)
        if not args.no_resume:
            ckpt_path, ckpt_state = find_latest_checkpoint()
            if ckpt_path:
                step = load_checkpoint(ckpt_path, critic, generator, d_opt, g_opt, device)
                print(f"[train] Resumed from step {step}", flush=True)
            else:
                print("[train] No checkpoint found, starting fresh", flush=True)
        else:
            print("[train] --no-resume set, starting fresh", flush=True)
            step = 0

    if step == 0 and args.reset:
        print("[train] --reset set, clearing checkpoints", flush=True)
        for f in DURABLE_CKPT.glob("*"):
            if f.is_file():
                f.unlink()
            elif f.is_dir():
                shutil.rmtree(f)
        for f in LOCAL_CKPT.glob("*"):
            if f.is_file():
                f.unlink()

    if step >= total_steps:
        print(f"[train] Already completed {step} steps, generating reports only", flush=True)
        generate_reports(critic, generator, data, train_values, holdout_values, train_count, eval_start, flat, validation, artifact_hash, config, step, time.time(), device, w_min, w_max, dscore_out, args.model_dir)
        print("[train] Done", flush=True)
        return

    train_tensor = torch.from_numpy(train_values).to(device)
    started = time.time()
    last_metrics = {}

    while step < total_steps:
        idx = torch.randperm(len(train_tensor))[:BATCH_SIZE]
        real = train_tensor[idx]
        critic.zero_grad()
        for _ in range(N_CRITIC):
            noise = torch.randn(BATCH_SIZE, seq_len, LATENT_DIM, device=device)
            d_loss, d_metrics = critic_loss(critic, generator, real, noise, config)
            d_loss.backward()
            d_opt.step()
            critic.zero_grad()

        noise = torch.randn(BATCH_SIZE, seq_len, LATENT_DIM, device=device)
        g_loss = generator_loss(critic, generator, noise)
        g_loss.backward()
        g_opt.step()
        g_opt.zero_grad()

        step += 1
        last_metrics = {
            "step": step,
            "d_real": d_metrics["d_real"].item(),
            "d_fake": d_metrics["d_fake"].item(),
            "wasserstein_gap": d_metrics["wasserstein_gap"].item(),
            "gp": d_metrics["gp"].item(),
            "d_loss": d_loss.item(),
            "g_loss": g_loss.item(),
        }

        if step % 100 == 0 or step == 1:
            print(
                f"[{step}/{total_steps}] D={last_metrics['d_loss']:.5f} "
                f"G={last_metrics['g_loss']:.5f} GP={last_metrics['gp']:.5f} "
                f"gap={last_metrics['wasserstein_gap']:.5f}",
                flush=True,
            )

        if step % 100 == 0:
            ckpt = LOCAL_CKPT / f"ckpt-{step:06d}.pt"
            save_checkpoint(ckpt, step, critic, generator, d_opt, g_opt)
            durable_ckpt = DURABLE_CKPT / ckpt.name
            save_checkpoint(durable_ckpt, step, critic, generator, d_opt, g_opt)
            (DURABLE_CKPT / "LATEST.json").write_text(
                json.dumps({"directory": ".", "prefix": durable_ckpt.stem, "step": step}),
                encoding="utf-8",
            )

    # Final artifacts
    torch.save(critic.state_dict(), RUN_DIR / "critic.pt")
    torch.save(generator.state_dict(), RUN_DIR / "generator.pt")
    generate_reports(critic, generator, data, train_values, holdout_values, train_count, eval_start, flat, validation, artifact_hash, config, step, started, device, w_min, w_max, dscore_out, args.model_dir)
    print("[train] Done", flush=True)


if __name__ == "__main__":
    main()
