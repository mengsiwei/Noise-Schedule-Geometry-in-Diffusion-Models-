import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from diffusion_homework.diffusion import GaussianDiffusion, save_schedule_plot
from diffusion_homework.model import DDPMUNet


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DDPM on CIFAR-10 with a chosen scheduler.")
    parser.add_argument("--schedule", choices=["linear", "cosine", "exponential"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-steps", type=int, default=50_000)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--bucket-count", type=int, default=10)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="noise-schedule-geometry")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def gradient_l2_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().pow(2).sum().item()
        total += grad_norm
    return total ** 0.5


def serializable_args(args: argparse.Namespace) -> dict:
    output = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def maybe_init_wandb(args, run_dir: Path):
    if not args.use_wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "wandb is not installed. Install requirements.txt or run without --use-wandb."
        ) from exc

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or f"{args.schedule}-steps{args.train_steps}",
        group="scheduler-comparison",
        tags=[args.schedule, "cifar10", "ddpm", "noise-schedule-geometry"],
        config={
            "schedule": args.schedule,
            "train_steps": args.train_steps,
            "timesteps": args.timesteps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": "AdamW",
            "dataset": "CIFAR-10",
            "image_size": args.image_size,
            "seed": args.seed,
            "bucket_count": args.bucket_count,
            "output_dir": str(run_dir),
        },
    )
    return run


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.output_dir / args.schedule
    checkpoints_dir = run_dir / "checkpoints"
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    transform_steps = []
    resize_cls = getattr(transforms, "Resize", None)
    if resize_cls is not None:
        transform_steps.append(resize_cls(args.image_size))
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    transform = transforms.Compose(transform_steps)
    dataset = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    data_iter = cycle(loader)

    model = DDPMUNet().to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    diffusion = GaussianDiffusion(args.schedule, timesteps=args.timesteps, device=device)
    wandb_run = maybe_init_wandb(args, run_dir)

    save_schedule_plot(args.schedule, args.timesteps, plots_dir / "snr_logsnr.png")

    metadata = {
        "schedule": args.schedule,
        "train_steps": args.train_steps,
        "timesteps": args.timesteps,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "dataset": "CIFAR-10",
        "device": str(device),
        "seed": args.seed,
    }
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with (run_dir / "schedule_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestep", "snr", "logsnr", "alpha_bar"])
        for idx in range(args.timesteps):
            writer.writerow(
                [
                    idx,
                    diffusion.schedule.snr[idx].item(),
                    diffusion.schedule.logsnr[idx].item(),
                    diffusion.schedule.alpha_bars[idx].item(),
                ]
            )

    bucket_count = args.bucket_count
    bucket_edges = np.linspace(0, args.timesteps, num=bucket_count + 1, dtype=int)
    bucket_loss_sum = np.zeros(bucket_count, dtype=np.float64)
    bucket_example_count = np.zeros(bucket_count, dtype=np.int64)
    bucket_sampled_count = np.zeros(bucket_count, dtype=np.int64)
    timestep_sampled_count = np.zeros(args.timesteps, dtype=np.int64)
    timestep_loss_sum = np.zeros(args.timesteps, dtype=np.float64)
    timestep_loss_count = np.zeros(args.timesteps, dtype=np.int64)

    log_path = run_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "grad_norm"])
        progress = tqdm(range(1, args.train_steps + 1), desc=f"train[{args.schedule}]")
        for step in progress:
            x0, _ = next(data_iter)
            x0 = x0.to(device)
            t = torch.randint(0, args.timesteps, (x0.shape[0],), device=device)

            optimizer.zero_grad(set_to_none=True)
            per_example_loss = diffusion.training_losses_per_example(model, x0, t)
            loss = per_example_loss.mean()
            loss.backward()
            grad_norm = gradient_l2_norm(model)
            optimizer.step()

            loss_value = loss.item()
            t_cpu = t.detach().cpu().numpy()
            per_example_loss_cpu = per_example_loss.detach().cpu().numpy()

            for timestep_idx, loss_item in zip(t_cpu, per_example_loss_cpu):
                timestep_sampled_count[timestep_idx] += 1
                timestep_loss_sum[timestep_idx] += float(loss_item)
                timestep_loss_count[timestep_idx] += 1

            bucket_indices = np.clip(
                np.searchsorted(bucket_edges[1:], t_cpu, side="right"),
                0,
                bucket_count - 1,
            )
            for bucket_idx, loss_item in zip(bucket_indices, per_example_loss_cpu):
                bucket_sampled_count[bucket_idx] += 1
                bucket_loss_sum[bucket_idx] += float(loss_item)
                bucket_example_count[bucket_idx] += 1

            if step % args.log_every == 0 or step == 1:
                writer.writerow([step, loss_value, grad_norm])
                f.flush()
                progress.set_postfix(loss=f"{loss_value:.4f}", grad=f"{grad_norm:.2f}")
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/step": step,
                            "train/loss": loss_value,
                            "train/grad_norm": grad_norm,
                        },
                        step=step,
                    )

            if step % args.save_every == 0 or step == args.train_steps:
                checkpoint_path = checkpoints_dir / f"step_{step:06d}.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "args": serializable_args(args),
                    },
                    checkpoint_path,
                )

    with (run_dir / "timestep_loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestep", "sample_count", "mean_loss"])
        for idx in range(args.timesteps):
            mean_loss = timestep_loss_sum[idx] / max(timestep_loss_count[idx], 1)
            writer.writerow([idx, int(timestep_sampled_count[idx]), mean_loss])

    with (run_dir / "bucket_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "bucket_id",
                "t_start",
                "t_end_exclusive",
                "sample_count",
                "sample_fraction",
                "mean_loss",
            ]
        )
        total_samples = int(bucket_sampled_count.sum())
        for bucket_idx in range(bucket_count):
            mean_loss = bucket_loss_sum[bucket_idx] / max(bucket_example_count[bucket_idx], 1)
            writer.writerow(
                [
                    bucket_idx,
                    int(bucket_edges[bucket_idx]),
                    int(bucket_edges[bucket_idx + 1]),
                    int(bucket_sampled_count[bucket_idx]),
                    float(bucket_sampled_count[bucket_idx] / max(total_samples, 1)),
                    mean_loss,
                ]
            )

    final_summary = {
        "final_logged_loss": loss_value,
        "final_grad_norm": grad_norm,
        "mean_grad_norm_logged": None,
        "bucket_count": bucket_count,
    }
    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        if rows:
            final_summary["mean_grad_norm_logged"] = float(
                np.mean([float(row["grad_norm"]) for row in rows])
            )
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    if wandb_run is not None:
        schedule_table = [
            [idx, diffusion.schedule.snr[idx].item(), diffusion.schedule.logsnr[idx].item()]
            for idx in range(args.timesteps)
        ]
        wandb_run.log(
            {
                "summary/final_logged_loss": final_summary["final_logged_loss"],
                "summary/final_grad_norm": final_summary["final_grad_norm"],
                "summary/mean_grad_norm_logged": final_summary["mean_grad_norm_logged"],
                "schedule/snr_logsnr_plot": wandb_run.Image(str(plots_dir / "snr_logsnr.png")),
                "schedule/stats_table": wandb_run.Table(
                    data=schedule_table,
                    columns=["timestep", "snr", "logsnr"],
                ),
            }
        )

        bucket_rows = []
        with (run_dir / "bucket_stats.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                bucket_rows.append(
                    [
                        int(row["bucket_id"]),
                        row["t_start"],
                        row["t_end_exclusive"],
                        int(row["sample_count"]),
                        float(row["sample_fraction"]),
                        float(row["mean_loss"]),
                    ]
                )

        timestep_rows = []
        with (run_dir / "timestep_loss.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                timestep_rows.append(
                    [
                        int(row["timestep"]),
                        int(row["sample_count"]),
                        float(row["mean_loss"]),
                    ]
                )

        wandb_run.log(
            {
                "analysis/bucket_stats": wandb_run.Table(
                    data=bucket_rows,
                    columns=[
                        "bucket_id",
                        "t_start",
                        "t_end_exclusive",
                        "sample_count",
                        "sample_fraction",
                        "mean_loss",
                    ],
                ),
                "analysis/timestep_loss": wandb_run.Table(
                    data=timestep_rows,
                    columns=["timestep", "sample_count", "mean_loss"],
                ),
            }
        )
        wandb_run.finish()


if __name__ == "__main__":
    main()
