# Project 2: Noise Schedule Geometry in Diffusion Models

This workspace is set up for a controlled comparison of three DDPM noise schedules on CIFAR-10:

- `linear`
- `cosine`
- `exponential`

This is not a text-to-image project. With `CIFAR-10` and a small DDPM U-Net, the correct framing is a controlled study of how noise schedules change the geometry of diffusion learning.

## Research Questions

1. How do `linear`, `cosine`, and `exponential` schedules change `SNR(t)` and `logSNR(t)`?
2. How is supervision distributed over timesteps under each schedule?
3. How does schedule choice affect gradient magnitude, training stability, and sample quality under the same training budget?

## Why Training Is Necessary

Training is necessary for the parts of the assignment about learning dynamics:

- `SNR(t)` and `logSNR(t)` can be computed analytically.
- supervision concentration, gradient magnitude, loss stability, and sample quality require trained models.

If compute is limited, use a staged design:

1. Run schedule-only plots.
2. Run a pilot at `10k` steps per schedule.
3. Run the full `50k`-step experiment if the pilot is stable.

## Controlled Experiment Design

Keep everything fixed except the scheduler:

- Dataset: `CIFAR-10`
- Image size: `32x32`
- Model: same `DDPM U-Net`
- Diffusion steps: `1000`
- Optimizer: `AdamW`
- Batch size: fixed across all runs
- Training steps: `50,000`
- Random seed: fixed

Independent variable:

- Noise scheduler: `linear`, `cosine`, `exponential`

Tracked outputs:

- `SNR(t)`
- `logSNR(t)`
- training loss over optimization steps
- gradient norm over optimization steps
- mean loss by exact timestep
- mean loss by timestep bucket
- timestep sampling fraction by bucket
- final generated image grid
- intermediate reverse-diffusion snapshots at selected timesteps

## Hypotheses To Test

- `linear` will typically reduce signal more uniformly in beta-space, but not uniformly in `SNR`.
- `cosine` will preserve usable signal longer across mid-to-late timesteps, often improving supervision balance.
- `exponential` may concentrate the learning problem more aggressively at one end of the trajectory, which may affect gradient stability and sample quality.

## Suggested Report Structure

1. Define each scheduler mathematically.
2. Plot `SNR(t)` and `logSNR(t)` for all three schedules.
3. Compare supervision distribution using exact-timestep and bucketed loss plots.
4. Compare training loss and gradient-norm curves.
5. Compare generated samples and denoising trajectories visually.
6. Discuss how schedule geometry changes where learning signal is concentrated.

## Files

- `train.py`: train one DDPM under one scheduler
- `sample.py`: generate final samples and denoising strips
- `plot_metrics.py`: compare schedule geometry and training dynamics
- `run_experiments.sh`: run all three experiments end to end
- `diffusion_homework/`: minimal DDPM implementation

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you want experiment tracking in Weights & Biases, log in first:

```bash
wandb login
```

## Conda Environment For This Machine

On this machine, the working CUDA environment is `wan21`. The base environment has an older PyTorch build that does not support the installed Blackwell GPUs, so use `wan21` for training.

Activate it in your own shell with:

```bash
conda activate wan21
```

Or run commands without activating:

```bash
conda run -n wan21 python train.py --schedule linear
```

## Training One Schedule

```bash
python train.py \
  --schedule linear \
  --output-dir outputs \
  --train-steps 50000 \
  --timesteps 1000 \
  --batch-size 128 \
  --bucket-count 10
```

## Sampling From a Trained Checkpoint

```bash
python sample.py \
  --schedule linear \
  --checkpoint outputs/linear/checkpoints/step_050000.pt \
  --output-dir outputs \
  --timesteps 1000
```

## Run Full Comparison

```bash
bash run_experiments.sh
```

Environment overrides are supported:

```bash
TRAIN_STEPS=10000 BATCH_SIZE=64 SAVE_EVERY=2000 LOG_EVERY=50 bash run_experiments.sh
```

To enable Weights & Biases logging:

```bash
USE_WANDB=1 WANDB_PROJECT=noise-schedule-geometry bash run_experiments.sh
```

Optional:

```bash
USE_WANDB=1 WANDB_PROJECT=noise-schedule-geometry WANDB_ENTITY=your_account bash run_experiments.sh
```

## Run In `wan21`

If you want to keep everything inside the correct conda environment explicitly:

```bash
conda activate wan21
bash run_experiments.sh
```

Or:

```bash
conda run -n wan21 bash run_experiments.sh
```

## Run Three Trainings In Parallel

Because you have 4 GPUs, you can run the three scheduler trainings at the same time and leave one GPU free.

In three terminals after `conda activate wan21`:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --schedule linear \
  --output-dir outputs_parallel \
  --train-steps 50000 \
  --timesteps 1000 \
  --batch-size 128
```

```bash
CUDA_VISIBLE_DEVICES=1 python train.py \
  --schedule cosine \
  --output-dir outputs_parallel \
  --train-steps 50000 \
  --timesteps 1000 \
  --batch-size 128
```

```bash
CUDA_VISIBLE_DEVICES=2 python train.py \
  --schedule exponential \
  --output-dir outputs_parallel \
  --train-steps 50000 \
  --timesteps 1000 \
  --batch-size 128
```

After all three finish, generate samples:

```bash
CUDA_VISIBLE_DEVICES=0 python sample.py \
  --schedule linear \
  --checkpoint outputs_parallel/linear/checkpoints/step_050000.pt \
  --output-dir outputs_parallel \
  --timesteps 1000
```

```bash
CUDA_VISIBLE_DEVICES=1 python sample.py \
  --schedule cosine \
  --checkpoint outputs_parallel/cosine/checkpoints/step_050000.pt \
  --output-dir outputs_parallel \
  --timesteps 1000
```

```bash
CUDA_VISIBLE_DEVICES=2 python sample.py \
  --schedule exponential \
  --checkpoint outputs_parallel/exponential/checkpoints/step_050000.pt \
  --output-dir outputs_parallel \
  --timesteps 1000
```

Then make the comparison plots:

```bash
python plot_metrics.py --output-dir outputs_parallel
```

## Optional Background Launch

If you prefer to start all three from one shell:

```bash
conda activate wan21
CUDA_VISIBLE_DEVICES=0 python train.py --schedule linear --output-dir outputs_parallel > linear.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python train.py --schedule cosine --output-dir outputs_parallel > cosine.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python train.py --schedule exponential --output-dir outputs_parallel > exponential.log 2>&1 &
wait
```

Then run the three `sample.py` commands and `plot_metrics.py` as shown above.

## Recommended Workflow

1. Run a pilot first, for example `TRAIN_STEPS=10000`.
2. Check `train_log.csv`, `gradient_comparison.png`, and a few checkpoints.
3. Run the full `50000`-step comparison.
4. Generate samples and comparison plots.

## Expected Outputs

Each scheduler writes to:

```text
outputs/<schedule>/
  metadata.json
  schedule_stats.csv
  train_log.csv
  timestep_loss.csv
  bucket_stats.csv
  summary.json
  checkpoints/
  plots/snr_logsnr.png
  samples/final_samples.png
  samples/denoising_strip.png
```

Combined comparison plots go to:

```text
outputs/comparison_plots/
  loss_comparison.png
  gradient_comparison.png
  snr_comparison.png
  bucket_comparison.png
  timestep_loss_comparison.png
  comparison_summary.csv
```

## What Each Metric Means

- `SNR(t)`, `logSNR(t)`: schedule geometry itself
- `train_log.csv`: optimization stability and convergence trend
- `wandb` dashboard: live per-step loss, gradient norm, summary tables, and sample images
- `gradient_comparison.png`: whether one schedule induces larger or more erratic updates
- `timestep_loss.csv`: which exact timesteps are harder for the model
- `bucket_stats.csv`: coarse supervision concentration over early, middle, late diffusion phases
- `denoising_strip.png`: qualitative reverse-process behavior
- `final_samples.png`: final sample quality under equal training budget

## Notes On Evaluation

For homework, this is already sufficient. If you want a stronger extension later, you can add:

- FID or Inception Score
- repeated seeds for variance estimates
- gradient variance across minibatches
- alternate timestep sampling strategies

## Minimal Write-Up Claim

The expected conclusion is not simply "one schedule is best." Instead, your goal is to explain:

- how each schedule redistributes noise over time
- how that changes the effective learning difficulty across timesteps
- whether that changes gradient behavior and stability
- whether that leads to better convergence or sample quality under the same training budget
