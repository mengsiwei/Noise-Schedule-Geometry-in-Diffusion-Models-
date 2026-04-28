import argparse
from pathlib import Path

import torch

from diffusion_homework.diffusion import GaussianDiffusion, save_denoising_strip, save_image_grid
from diffusion_homework.model import DDPMUNet


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images from a trained DDPM.")
    parser.add_argument("--schedule", choices=["linear", "cosine", "exponential"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="noise-schedule-geometry")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument(
        "--capture-steps",
        type=int,
        nargs="*",
        default=[999, 750, 500, 250, 100, 0],
        help="Reverse diffusion steps to save for denoising visualization.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DDPMUNet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    diffusion = GaussianDiffusion(args.schedule, timesteps=args.timesteps, device=device)
    images, captured = diffusion.sample(
        model,
        image_size=args.image_size,
        batch_size=args.batch_size,
        channels=3,
        capture_steps=args.capture_steps,
    )

    sample_dir = args.output_dir / args.schedule / "samples"
    save_image_grid(images, sample_dir / "final_samples.png", nrow=4)
    save_denoising_strip(captured, sample_dir / "denoising_strip.png")

    if args.use_wandb:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "wandb is not installed. Install requirements.txt or run without --use-wandb."
            ) from exc

        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name or f"{args.schedule}-samples",
            group="scheduler-comparison-samples",
            tags=[args.schedule, "samples", "cifar10", "ddpm"],
            config={
                "schedule": args.schedule,
                "timesteps": args.timesteps,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
                "checkpoint": str(args.checkpoint),
            },
        )
        run.log(
            {
                "samples/final_grid": run.Image(str(sample_dir / "final_samples.png")),
                "samples/denoising_strip": run.Image(str(sample_dir / "denoising_strip.png")),
            }
        )
        run.finish()


if __name__ == "__main__":
    main()
