# APLICALR first U-Net pilot report

Run date 1 December 2026

## Baseline result

The epoch 29 checkpoint achieved **0.306 mean Dice** and **0.184 mean IoU** on the 19 frames of held-out video Image012. Every frame showed some overlap with its reference mask. The predicted masks averaged 23.4% of the reference mask area per frame, indicating substantial under-segmentation. Per-frame Dice ranged from 0.139 to 0.481, with a median of 0.298.

| Evaluation split at epoch 29 | Frames | Mean Dice | Mean IoU |
| --- | ---: | ---: | ---: |
| Training | 156 | 0.862 | 0.762 |
| Validation | 18 | 0.420 | 0.268 |
| Held-out video Image012 | 19 | 0.306 | 0.184 |

The training metrics were logged during the epoch as optimizer updates occurred. The validation and test metrics were computed with the trained weights fixed. The training-to-validation gap suggests limited generalization in this pilot. The test covers one video, patient overlap across splits is unknown, and the source labels include provisional and tracked masks.

## Run configuration

- Dataset verification passed for all 193 grayscale image-mask pairs at 512 × 512. Source videos stayed within one split. Masks used 0 for background and 1 for nerve.
- The grayscale U-Net started from random initialization with seed 17. It trained for 30 epochs at batch size 2 on an NVIDIA T400 using PyTorch 2.7.1+cu128.
- The training loss combined binary cross-entropy and soft Dice. Padding was excluded from loss and metrics. Binary predictions used a probability threshold of 0.5. Reported Dice and IoU are means across frames.
- The script selected epoch 29 by highest mean validation Dice. The four-pair setup check ran for 20 epochs. Its training loss fell from 1.377 to 1.160, and all four final thresholded prediction masks were empty.

## Files to open

- [Training and validation history](runs/pilot/history.json)
- [Selected model checkpoint](runs/pilot/best.pt)
- [Held-out video metrics](runs/test/metrics.json)
- [Per-frame Dice and IoU](runs/test/per_frame.csv)
- [Lowest-scoring preview, frame 00050](runs/test/previews/Image012_frame_00050.png)
- [Highest-scoring preview, frame 00150](runs/test/previews/Image012_frame_00150.png)
- [Four-pair check history](runs/smoke/history.json)
- [Lab instructions](LAB-START.md)

## Evaluate a later run

1. Record the dataset version and split, seed, epoch count, batch size, loss, and prediction threshold. Keep Image012 out of training and tuning. Use the validation split to choose the checkpoint and any threshold changes.
2. For a direct baseline comparison, use the same test frames, padding exclusion, and frame-averaged Dice and IoU. Report scores at 0.5 for comparability and record any additional threshold selected on validation.
3. Run evaluation from the extracted lab folder. The command below reproduces the baseline evaluation in a fresh directory. For a later run, substitute its validation-selected checkpoint and a new output directory. The evaluator checks that the checkpoint was trained on the verified dataset.

~~~powershell
.\.venv\Scripts\python.exe scripts/train_pilot.py evaluate --checkpoint runs/pilot/best.pt --output runs/test-repeat
~~~

4. Compare the new mean Dice and IoU against 0.306 and 0.184. Compare the same frames in both per-frame CSVs, then inspect the previews for missed nerve area and false positives. Note any mask quality issues you see.
5. Report the result as held-out-video performance. Use additional held-out videos with confirmed patient separation when estimating performance across patients.
