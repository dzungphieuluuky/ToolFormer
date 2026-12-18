# KL Ablation Study Results

**Date:** <!-- date -->
**Mode:** GRPO / RC-GRPO
**Steps per arm:** 500

## Arms

| Arm | β | Description | Reference |
|-----|---|-------------|-----------|
| A | 0.0 | Reference-free | DAPO, GTPO, TRL default |
| B | 0.001 | Minimal safety net | GRPO-Zero |
| C | 0.01 | Moderate (best in literature) | arXiv 2512.07611 |
| D | Adaptive | β_eff = β_base × (1 − acc)² | FG-ExPO arXiv 2605.11403 |

## Results Table

| Arm | Final Func Reward | Final Format Reward | Final Arg Reward | Final Exec Reward | KL(π ∥ π_ref) | Mean Resp Len | Grad Norm |
|-----|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| A (0.0) | | | | | N/A | | |
| B (0.001) | | | | | | | |
| C (0.01) | | | | | | | |
| D (adaptive) | | | | | | | |

## Reward Curves

<!-- Insert wandb or local plots here -->

## Key Observations

- **Which arm converged fastest?** :
- **Which arm had most stable training?** :
- **Did β=0 cause any instability?** :
- **Did adaptive β match or exceed the best fixed β?** :
- **Length collapse detected in any arm?** :
- **Best arm overall** :

## Interpretations

### β=0 (reference-free)
- *Theory*: No KL constraint → policy can explore freely, but may drift
- *Observed*: <!-- fill after run -->

### β=0.001
- *Theory*: Minimal safety net prevents catastrophic drift
- *Observed*: <!-- fill after run -->

### β=0.01
- *Theory*: Moderate — best in comparative analysis
- *Observed*: <!-- fill after run -->

### Adaptive (FG-ExPO)
- *Theory*: Scales β by (1 - acc)² — high exploration when failing, high stability when succeeding
- *Observed*: <!-- fill after run -->

## Conclusion

<!-- Recommendation: which β should be the new default? -->

---

*Baseline: current default β=0.1 (not included in ablation as literature consistently shows it degrades performance).*
