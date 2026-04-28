---
marp: true
theme: default
paginate: true
title: Noise Schedule Geometry in Diffusion Models
---

# Noise Schedule Geometry in Diffusion Models

Comparing `linear`, `cosine`, and `exponential` schedules on `CIFAR-10` with a small `DDPM U-Net`

- Training budget: `50,000` steps
- Optimizer: `AdamW`
- Outputs analyzed from `outputs_parallel/`

Notes:
This deck summarizes the completed experiment rather than a hypothetical design. The goal is to explain how the noise schedule changes SNR geometry, effective supervision, training behavior, and final sample quality.

---

# 1. Research Question

- How do different schedules change `SNR(t)` and `logSNR(t)`?
- How is supervision distributed over timesteps under each schedule?
- How does schedule choice affect optimization stability and image quality?

Controlled variables:

- same dataset: `CIFAR-10`
- same model: small `DDPM U-Net`
- same optimizer: `AdamW`
- same training steps: `50k`
- only the scheduler changes

Notes:
The central idea is that the scheduler changes the geometry of the denoising problem. Even if the model and optimizer are fixed, the learning problem itself is reshaped because the signal and noise mixture differs over time.

---

# 2. Experimental Setup

- Schedules tested: `linear`, `cosine`, `exponential`
- Diffusion steps: `1000`
- Training metrics:
  - loss
  - gradient norm
  - mean loss by exact timestep
  - mean loss by timestep bucket
- Qualitative outputs:
  - final sample grids
  - denoising strips

Key files:

- [comparison_summary.csv](/home/siweim/code/homework/outputs_parallel/comparison_plots/comparison_summary.csv)
- [loss_comparison.png](/home/siweim/code/homework/outputs_parallel/comparison_plots/loss_comparison.png)
- [gradient_comparison.png](/home/siweim/code/homework/outputs_parallel/comparison_plots/gradient_comparison.png)

Notes:
The bucketed statistics are important because the assignment asks about supervision distribution. Uniform timestep sampling alone is not enough; we need to see where the objective is actually hard.

---

# 3. Schedule Geometry: SNR and logSNR

![w:1100](../outputs_parallel/comparison_plots/snr_comparison.png)

Selected `logSNR(t)` values:

- Linear: `t=250 -> 0.086`, `t=500 -> -2.47`
- Cosine: `t=250 -> 1.70`, `t=500 -> -0.031`
- Exponential: `t=250 -> -2.96`, `t=500 -> -6.01`

Notes:
Cosine preserves signal much longer than the others, especially in the middle of the diffusion chain. Exponential destroys signal much earlier. Linear sits between them. This is the first place where the learning problems clearly diverge.

---

# 4. Optimization Outcome: Training Loss

![w:950](../outputs_parallel/comparison_plots/loss_comparison.png)

Final logged loss:

- `linear`: `0.0221`
- `cosine`: `0.0471`
- `exponential`: `0.00447`

Best logged loss:

- `linear`: `0.0173`
- `cosine`: `0.0396`
- `exponential`: `0.00360`

Notes:
In this run, exponential was clearly easiest to optimize. Cosine, despite preserving signal longer, had the highest loss almost throughout training. That is already evidence that “more preserved signal” does not automatically mean “easier learning” under a fixed budget.

---

# 5. Gradient Stability

![w:950](../outputs_parallel/comparison_plots/gradient_comparison.png)

Mean gradient norm:

- `linear`: `0.0929`
- `cosine`: `0.1017`
- `exponential`: `0.0776`

Observation:

- all schedules have an early spike
- all settle quickly
- no persistent instability
- exponential has the lowest average gradient norm

Notes:
This is useful because the assignment explicitly mentions gradient magnitude and training stability. The experiment does not show unstable divergence, but it does show that the schedules induce different gradient scales. Exponential achieved lower loss with lower average gradient norm, which is a strong sign of efficient optimization here.

---

# 6. Uniform Sampling Did Not Mean Uniform Supervision

![w:1150](../outputs_parallel/comparison_plots/bucket_comparison.png)

Key result:

- timestep sampling fraction stayed near `0.10` in every bucket
- but bucket loss was highly nonuniform

Early/late bucket loss ratio:

- `linear`: `243.39`
- `cosine`: `114.76`
- `exponential`: `91.22`

Notes:
This slide directly answers the “distribution of supervision” part of the project. The sampler was uniform, but the effective supervision was not. Early timesteps contribute far more learning signal because their loss is much larger.

---

# 7. Exact Timestep Difficulty

![w:1000](../outputs_parallel/comparison_plots/timestep_loss_comparison.png)

Interpretation:

- hardest region is the earliest part of the chain
- difficulty falls sharply as timestep increases
- exponential stays lowest across most of the trajectory
- cosine remains hardest for much of training

Notes:
This plot is stronger than the bucket plot because it shows the whole trajectory. It makes the learning geometry visible: each schedule creates a different loss landscape across time. Exponential appears to simplify the denoising problem over most timesteps in this specific setup.

---

# 8. Visual Samples

Linear vs Cosine vs Exponential

![w:220](../outputs_parallel/linear/samples/final_samples.png)
![w:220](../outputs_parallel/cosine/samples/final_samples.png)
![w:220](../outputs_parallel/exponential/samples/final_samples.png)

Visual ranking in this run:

1. `exponential`
2. `linear`
3. `cosine`

Notes:
Exponential produces the clearest CIFAR-like animal and vehicle structure. Linear gives recognizable but blurrier results. Cosine shows several degenerate or near-empty outputs. This matters because the project asks whether schedule choice changes sample quality, not only scalar training metrics.

---

# 9. Denoising Trajectories

Linear:

![w:1000](../outputs_parallel/linear/samples/denoising_strip.png)

Cosine and Exponential:

![w:500](../outputs_parallel/cosine/samples/denoising_strip.png)
![w:500](../outputs_parallel/exponential/samples/denoising_strip.png)

Observation:

- linear and exponential recover visible structure late in reverse diffusion
- cosine remains much weaker in this run

Notes:
The denoising strip is useful because it shows not just the endpoint, but how the reverse process organizes information. Exponential appears to recover recognizable content late but reliably. Cosine’s strip suggests collapse or much weaker reconstruction dynamics here.

---

# 10. Conclusion and Limitations

Main conclusion:

- The noise schedule strongly reshaped the geometry of learning.
- Uniform timestep sampling still produced nonuniform effective supervision.
- In this run, `exponential` gave the best combination of:
  - lowest loss
  - lower average gradient norm
  - best visual sample quality

Limitations:

- one seed
- no FID or Inception Score
- small model and fixed training budget
- visual quality evaluated qualitatively

Notes:
The safest conclusion is not “exponential is always best.” The correct claim is narrower: under this architecture, dataset, and training budget, exponential produced the most favorable learning geometry and the best outputs among the tested schedules. A stronger future study would repeat with multiple seeds and quantitative sample-quality metrics.
