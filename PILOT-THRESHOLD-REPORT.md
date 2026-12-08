# APLICALR pilot threshold comparison

The original epoch 29 checkpoint (482,449 trainable parameters) was reused without retraining. The verified split contained 156 training frames, 18 validation frames from Image010 and 19 test frames from Image012. Frames from the same video stayed together. The original run used 30 epochs, batch size 2, seed 17 and BCE plus soft Dice loss. Inference used PyTorch 2.7.1+cu128 on CUDA. Padding was excluded and metrics were averaged across frames. Area ratio is predicted mask area divided by reference mask area per frame, then averaged.

## Threshold selection on Image010

| Threshold | Dice | IoU | Precision | Recall | Area ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.4238 | 0.2704 | 0.3408 | 0.5801 | 1.7711 |
| 0.3 | 0.4229 | 0.2697 | 0.3456 | 0.5642 | 1.6989 |
| 0.4 | 0.4218 | 0.2688 | 0.3495 | 0.5510 | 1.6415 |
| 0.5 | 0.4204 | 0.2678 | 0.3532 | 0.5380 | 1.5858 |

The threshold of 0.2 had the highest mean validation Dice. Relative to 0.5, it increased recall by 4.2 percentage points and reduced precision by 1.2 percentage points.

## Held-out video Image012

| Threshold | Dice | IoU | Precision | Recall | Area ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.3057 | 0.1837 | 0.8349 | 0.1925 | 0.2342 |
| 0.2 | 0.3376 | 0.2065 | 0.8227 | 0.2184 | 0.2702 |

Image012 was evaluated after threshold selection. The 0.5 evaluation reproduced the original Dice and IoU at the reported precision. The lower threshold recovered more reference area and reduced precision by 1.2 percentage points. At 0.2, frame 00150 had the highest Dice (0.506) and showed overlap with the rounded region on the right, with added false positives near prediction edges. Frame 00050 had the lowest Dice (0.166) and missed most of the broad reference regions on the right while expanding small detached detections to their left.

All 19 test references have outline-repair entries. Apparent errors are measured against those repaired references. Patient overlap is unknown, so the results describe held-out-video performance.

## Reproduction files

Use the verified dataset and the original checkpoint at `results/baseline/best.pt`. Run the following in a Python environment with PyTorch and use a fresh output directory.

```powershell
python scripts/sweep_pilot_thresholds.py --checkpoint results/baseline/best.pt --results results/reproduction
```

The original comparison outputs are in `results/threshold-sweep/`, `results/test-threshold-0.5/` and `results/test-threshold-selected/`. The standalone baseline is summarized in [PILOT-EVALUATION-REPORT.md](PILOT-EVALUATION-REPORT.md).
