"""Short, reproducible WGAN-GP benchmark — PyTorch CPU/GPU."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.wgan_artifacts import sha256_file, validate_artifacts
from scripts.wgan_gp_core import (
    WGANGPConfig,
    build_models,
    critic_loss,
    generator_loss,
)


def environment_report() -> dict:
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        try:
            report["cuda_device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        report["nvidia_smi"] = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi_error"] = str(exc)
    return report


def load_data(data_dir: Path):
    validation = validate_artifacts(data_dir, require_manifest=True)
    windows = np.load(data_dir / "market_windows.npy", allow_pickle=False).astype(np.float32)
    w_min = windows.min(axis=(0, 1), keepdims=True).astype(np.float32)
    w_max = windows.max(axis=(0, 1), keepdims=True).astype(np.float32)
    normalized = ((windows - w_min) / (w_max - w_min + 1e-8)).astype(np.float32)
    return validation, normalized, w_min, w_max


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 100 <= args.steps <= 500:
        raise ValueError("Benchmark steps must be between 100 and 500")

    env = environment_report()
    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("--require-gpu was set but PyTorch detected no CUDA")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[benchmark] Python={env['python']} Torch={env['torch']}", flush=True)
    print(f"[benchmark] Physical devices: {env}", flush=True)

    print(f"[benchmark] Phase 1: Loading data from {args.data_dir} ...", flush=True)
    t0 = time.time()
    validation, data, w_min, w_max = load_data(args.data_dir)
    print(f"[benchmark] load_data took {time.time() - t0:.2f}s", flush=True)
    seq_len, n_features = data.shape[1:]
    print(f"[benchmark] Data shape={data.shape} dtype={data.dtype}", flush=True)

    print(f"[benchmark] Phase 2: Building models ...", flush=True)
    t0 = time.time()
    config = WGANGPConfig()
    critic, generator = build_models(seq_len, n_features, config)
    d_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_learning_rate, betas=(config.beta_1, config.beta_2))
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=config.generator_learning_rate, betas=(config.beta_1, config.beta_2))
    print(f"[benchmark] build_models took {time.time() - t0:.2f}s", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic = critic.to(device)
    generator = generator.to(device)
    print(f"[benchmark] Device: {device}", flush=True)

    print(f"[benchmark] Phase 3: Warmup + {args.steps} steps ...", flush=True)
    real = torch.from_numpy(data[: args.batch_size]).to(device)
    print(f"[benchmark] real tensor device: {real.device}", flush=True)
    records = []
    started = time.time()
    step_times = []

    with torch.no_grad():
        _ = critic(real)
        _ = generator(torch.randn(args.batch_size, seq_len, config.latent_dim, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    
    # Warmup backward pass to initialize CUDA context
    if device.type == "cuda":
        warmup_noise = torch.randn(2, seq_len, config.latent_dim, device=device)
        warmup_real = real[:2]
        warmup_d_loss, _ = critic_loss(critic, generator, warmup_real, warmup_noise, config)
        warmup_g_loss = generator_loss(critic, generator, warmup_noise)
        warmup_d_loss.backward(retain_graph=True)
        warmup_g_loss.backward()
        critic.zero_grad()
        generator.zero_grad()
        torch.cuda.synchronize(device)
        print("[benchmark] CUDA context initialized", flush=True)
    
    print("[benchmark] Warmup done", flush=True)

    for step in range(args.steps):
        ts = time.time()
        real_batch = real[torch.randint(0, args.batch_size, (args.batch_size,))]
        critic.zero_grad()
        for _ in range(config.n_critic):
            noise = torch.randn(args.batch_size, seq_len, config.latent_dim, device=device)
            d_loss, d_metrics = critic_loss(critic, generator, real_batch, noise, config)
            d_loss.backward()
            d_optimizer.step()
            critic.zero_grad()

        noise = torch.randn(args.batch_size, seq_len, config.latent_dim, device=device)
        g_loss = generator_loss(critic, generator, noise)
        g_loss.backward()
        g_optimizer.step()
        g_optimizer.zero_grad()

        step_times.append(time.time() - ts)
        row = {
            "step": step + 1,
            "d_real": d_metrics["d_real"].detach().item(),
            "d_fake": d_metrics["d_fake"].detach().item(),
            "wasserstein_gap": d_metrics["wasserstein_gap"].detach().item(),
            "gp": d_metrics["gp"].detach().item(),
            "d_loss": d_loss.detach().item(),
            "g_loss": g_loss.detach().item(),
        }
        records.append(row)
        if (step + 1) % 50 == 0 or step == 0:
            recent = step_times[-min(50, len(step_times)):]
            print(
                f"[{step + 1}/{args.steps}] D={row['d_loss']:.5f} "
                f"G={row['g_loss']:.5f} GP={row['gp']:.5f} "
                f"gap={row['wasserstein_gap']:.5f} "
                f"step_time={sum(recent)/len(recent):.3f}s",
                flush=True,
            )

    print(f"[benchmark] Phase 4: Final scoring ...", flush=True)
    critic.eval()
    with torch.no_grad():
        scores = []
        for start in range(0, len(data), args.batch_size):
            batch = torch.from_numpy(data[start : start + args.batch_size]).to(device)
            scores.extend(critic(batch).squeeze(1).cpu().numpy().reshape(-1))
    scores = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise RuntimeError("Benchmark produced non-finite critic scores")
    print(f"[benchmark] Scoring done. shape={scores.shape}", flush=True)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "wgan_gp_benchmark",
        "framework": "pytorch",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "elapsed_seconds": time.time() - started,
        "environment": env,
        "artifact_validation": validation,
        "artifact_manifest_sha256": sha256_file(args.data_dir / "market_windows_manifest.json"),
        "normalization": {
            "w_min": w_min.reshape(-1).tolist(),
            "w_max": w_max.reshape(-1).tolist(),
        },
        "score_summary": {
            "count": int(scores.size),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "quantiles": {
                str(q): float(np.quantile(scores, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)
            },
            "semantics": "raw_unbounded_critic_score",
        },
        "records": records,
    }
    with (args.report_dir / "benchmark_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(args.report_dir / "benchmark_scores.npz", scores=scores)
    print(json.dumps(report["score_summary"], indent=2))


if __name__ == "__main__":
    sys.exit(main())
