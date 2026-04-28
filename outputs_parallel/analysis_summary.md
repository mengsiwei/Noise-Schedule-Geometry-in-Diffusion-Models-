# Analysis Summary: Noise Schedule Geometry in Diffusion Models

This analysis is based on the completed experiment in `outputs_parallel/` using:

- dataset: `CIFAR-10`
- model: small `DDPM U-Net`
- optimizer: `AdamW`
- training budget: `50,000` steps
- schedulers: `linear`, `cosine`, `exponential`

## Executive Summary

The strongest result in this run is that the **exponential schedule outperformed both linear and cosine** on the tracked optimization metrics and on final sample quality.

From `comparison_summary.csv`:

- `linear`: final logged loss `0.0221`, best logged loss `0.0173`
- `cosine`: final logged loss `0.0471`, best logged loss `0.0396`
- `exponential`: final logged loss `0.00447`, best logged loss `0.00360`

Qualitatively:

- `exponential` produced the clearest CIFAR-like images in `exponential/samples/final_samples.png`
- `linear` produced recognizable but blurrier samples in `linear/samples/final_samples.png`
- `cosine` produced the weakest final sample grid in `cosine/samples/final_samples.png`, with several nearly blank or collapsed outputs

## Main Interpretation

The key project question is not only which schedule gets lower loss, but **how the schedule reshapes where learning happens over timesteps**.

This run shows:

1. The timestep sampler was nearly uniform by design.
2. The effective supervision was **not** uniform.
3. Early timesteps carried much larger per-example loss than later timesteps.
4. The choice of noise schedule changed how sharply that difficulty was concentrated.

This means the geometry of learning is controlled more by the schedule-induced signal structure than by the raw fact that timesteps are sampled uniformly.

## Schedule Geometry

Selected `logSNR(t)` values from `schedule_stats.csv`:

### Linear

- `t=0`: `9.21`
- `t=100`: `2.14`
- `t=250`: `0.086`
- `t=500`: `-2.47`
- `t=999`: `-10.12`

### Cosine

- `t=0`: `10.09`
- `t=100`: `3.53`
- `t=250`: `1.70`
- `t=500`: `-0.031`
- `t=999`: `-19.84`

### Exponential

- `t=0`: `4.42`
- `t=100`: `-0.859`
- `t=250`: `-2.96`
- `t=500`: `-6.01`
- `t=999`: `-12.0`

Interpretation:

- `cosine` preserves signal much longer into the middle of the diffusion chain.
- `linear` decays more steadily.
- `exponential` removes signal much earlier, so the mid and late timesteps are strongly noise-dominated.

## Training Loss

From `loss_comparison.png` and `comparison_summary.csv`:

- `exponential` converged to the lowest loss by a large margin.
- `linear` converged to a moderate loss.
- `cosine` remained the highest throughout most of training.

Approximate averages from `train_log.csv`:

- `linear`: mean logged loss `0.0344`
- `cosine`: mean logged loss `0.0615`
- `exponential`: mean logged loss `0.00963`

Interpretation:

- In this specific training budget and model size, `exponential` made the denoising objective easiest to optimize.
- `cosine` preserved more signal, but that did not translate into better loss or better samples here.

## Gradient Behavior and Stability

From `gradient_comparison.png`:

- all three schedules had a large initial gradient spike around step 1
- all three decayed quickly into a stable low-gradient regime
- no schedule showed sustained gradient explosion

From `comparison_summary.csv`:

- `linear`: mean gradient norm `0.0929`
- `cosine`: mean gradient norm `0.1017`
- `exponential`: mean gradient norm `0.0776`

Interpretation:

- `exponential` had the lowest average gradient norm while also achieving the lowest loss
- this suggests its optimization path was not only successful, but also relatively stable
- `cosine` had the highest average gradient norm and the worst final loss

## Supervision Distribution

The left panel of `bucket_comparison.png` shows that sampled timestep fractions were all near `0.10` per bucket. That confirms the sampler itself was essentially uniform.

The right panel of `bucket_comparison.png` and `timestep_loss_comparison.png` show the real story:

- early timesteps had much larger mean per-example loss
- later timesteps had very small mean loss
- therefore the effective learning signal was concentrated much more heavily in early timesteps

Early-vs-late bucket loss ratios:

- `linear`: early/late `243.39`
- `cosine`: early/late `114.76`
- `exponential`: early/late `91.22`

Interpretation:

- `linear` and `cosine` both still place much stronger effective supervision in early timesteps
- `exponential` produces lower loss across the whole trajectory, and especially compresses the gap between middle and late timesteps
- even when timestep sampling is uniform, the **difficulty profile** is not uniform

## Visual Quality

From the final sample grids:

- `exponential`: best visual fidelity in this experiment; several samples show clear animal or vehicle structure
- `linear`: recognizable classes appear, but with blur and weaker object boundaries
- `cosine`: several outputs are near-empty or severely degraded, indicating poor usable sampling quality in this run

From the denoising strips:

- `linear` and `exponential` both recover visible structure late in reverse diffusion
- `cosine` shows much weaker recovery and more collapse in the saved strip

Important caution:

- this is a single-seed experiment
- sample quality should be interpreted as evidence for this run, not a universal claim about all cosine schedules

## Final Conclusion

For this experiment, the **exponential schedule** was the strongest choice under the fixed training budget.

Why:

- lowest final and best loss
- lowest mean gradient norm
- best final visual samples
- lower per-timestep loss over most of the diffusion trajectory

Conceptual takeaway:

- the schedule changes `SNR(t)` and `logSNR(t)`
- that changes which timesteps are easy or hard
- that changes where supervision is effectively concentrated
- that reshapes training geometry and final generation behavior

## Limitations

- only one seed
- no FID or Inception Score
- only one model size and one optimizer setting
- sample quality assessed visually
- `cosine` underperformed here, but might improve with a different training budget or architecture

## Strong Short Thesis Statement

Under identical architecture and optimization settings, the noise schedule substantially changed the geometry of learning. Although timesteps were sampled uniformly, supervision was concentrated unevenly across the diffusion chain. In this run, the exponential schedule produced the most favorable optimization and generation outcomes, while cosine preserved signal longer but did not translate that advantage into better convergence or better samples.
