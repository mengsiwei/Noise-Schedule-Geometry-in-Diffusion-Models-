import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Plot scheduler comparison metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    schedules = ["linear", "cosine", "exponential"]
    output_dir = args.output_dir
    plots_dir = output_dir / "comparison_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    fig_grad, ax_grad = plt.subplots(figsize=(8, 5))
    fig_snr, axes_snr = plt.subplots(1, 2, figsize=(12, 4))
    fig_bucket, axes_bucket = plt.subplots(1, 2, figsize=(12, 4))
    fig_timestep, ax_timestep = plt.subplots(figsize=(10, 5))
    summary_rows = []

    for schedule in schedules:
        run_dir = output_dir / schedule
        loss_rows = read_csv(run_dir / "train_log.csv")
        sched_rows = read_csv(run_dir / "schedule_stats.csv")
        bucket_rows = read_csv(run_dir / "bucket_stats.csv")
        timestep_rows = read_csv(run_dir / "timestep_loss.csv")
        summary = read_json(run_dir / "summary.json")

        loss_steps = [int(row["step"]) for row in loss_rows]
        loss_values = [float(row["loss"]) for row in loss_rows]
        grad_values = [float(row["grad_norm"]) for row in loss_rows]
        timesteps = [int(row["timestep"]) for row in sched_rows]
        snr_values = [float(row["snr"]) for row in sched_rows]
        logsnr_values = [float(row["logsnr"]) for row in sched_rows]
        timestep_mean_loss = [float(row["mean_loss"]) for row in timestep_rows]
        bucket_labels = [
            f"{row['t_start']}-{int(row['t_end_exclusive']) - 1}"
            for row in bucket_rows
        ]
        bucket_sample_fraction = [float(row["sample_fraction"]) for row in bucket_rows]
        bucket_mean_loss = [float(row["mean_loss"]) for row in bucket_rows]

        ax_loss.plot(loss_steps, loss_values, label=schedule)
        ax_grad.plot(loss_steps, grad_values, label=schedule)
        axes_snr[0].plot(timesteps, snr_values, label=schedule)
        axes_snr[1].plot(timesteps, logsnr_values, label=schedule)
        ax_timestep.plot(timesteps, timestep_mean_loss, label=schedule)
        axes_bucket[0].plot(bucket_labels, bucket_sample_fraction, marker="o", label=schedule)
        axes_bucket[1].plot(bucket_labels, bucket_mean_loss, marker="o", label=schedule)
        summary_rows.append(
            {
                "schedule": schedule,
                "final_logged_loss": summary["final_logged_loss"],
                "final_grad_norm": summary["final_grad_norm"],
                "mean_grad_norm_logged": summary["mean_grad_norm_logged"],
                "best_logged_loss": min(loss_values),
            }
        )

    ax_loss.set_title("Training Loss Comparison")
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel("MSE loss")
    ax_loss.legend()
    fig_loss.tight_layout()
    fig_loss.savefig(plots_dir / "loss_comparison.png")
    plt.close(fig_loss)

    ax_grad.set_title("Gradient Norm Comparison")
    ax_grad.set_xlabel("training step")
    ax_grad.set_ylabel("L2 gradient norm")
    ax_grad.legend()
    fig_grad.tight_layout()
    fig_grad.savefig(plots_dir / "gradient_comparison.png")
    plt.close(fig_grad)

    axes_snr[0].set_title("SNR(t) Comparison")
    axes_snr[0].set_xlabel("timestep")
    axes_snr[0].set_ylabel("SNR")
    axes_snr[0].legend()

    axes_snr[1].set_title("logSNR(t) Comparison")
    axes_snr[1].set_xlabel("timestep")
    axes_snr[1].set_ylabel("logSNR")
    axes_snr[1].legend()

    fig_snr.tight_layout()
    fig_snr.savefig(plots_dir / "snr_comparison.png")
    plt.close(fig_snr)

    axes_bucket[0].set_title("Supervision Sampling Fraction by Timestep Bucket")
    axes_bucket[0].set_xlabel("timestep bucket")
    axes_bucket[0].set_ylabel("sample fraction")
    axes_bucket[0].tick_params(axis="x", rotation=45)
    axes_bucket[0].legend()

    axes_bucket[1].set_title("Mean Training Loss by Timestep Bucket")
    axes_bucket[1].set_xlabel("timestep bucket")
    axes_bucket[1].set_ylabel("mean per-example loss")
    axes_bucket[1].tick_params(axis="x", rotation=45)
    axes_bucket[1].legend()
    fig_bucket.tight_layout()
    fig_bucket.savefig(plots_dir / "bucket_comparison.png")
    plt.close(fig_bucket)

    ax_timestep.set_title("Mean Training Loss by Exact Timestep")
    ax_timestep.set_xlabel("timestep")
    ax_timestep.set_ylabel("mean per-example loss")
    ax_timestep.legend()
    fig_timestep.tight_layout()
    fig_timestep.savefig(plots_dir / "timestep_loss_comparison.png")
    plt.close(fig_timestep)

    summary_path = plots_dir / "comparison_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "schedule",
                "final_logged_loss",
                "final_grad_norm",
                "mean_grad_norm_logged",
                "best_logged_loss",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
