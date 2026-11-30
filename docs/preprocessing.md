# APLICALR dataset preparation

## Run the pipeline

From the repository root, use the existing Python environment. The new workflow imports NumPy, OpenCV and scikit-image alongside the standard library.

    .venv/Scripts/python.exe -B scripts/prepare_dataset.py extract group-a-new
    .venv/Scripts/python.exe -B scripts/check_prepare_dataset.py --run group-a-new

Use a fresh run name for each extraction. Reports, native-resolution candidates and review previews are stored under data/06_dataset/runs/. An interrupted extraction can leave an incomplete run. A complete run has summary.json. Step 5 samples approximately 5.6–7.4 frames per second on the six supplied pairs. A smaller --step increases temporal coverage and review work. A larger --window can help investigate larger offsets, but wide windows make confusing similar frames more likely.

The extraction uses the six explicit video IDs and per-video regions in scripts/config.py. It streams both videos, estimates the matching index using the FPS ratio and compares nearby source frames on ultrasound content with annotation-colored regions excluded. Frame indices are zero-based. Low similarity or incompatible geometry rejects a candidate. Ambiguous or shifted matches are recorded for review. This assumes broadly synchronized exports with comparable geometry and timing. Temporal edits, variable frame rates or shifted crops may require separate registration.

Mask extraction looks for added green with both HSV and chroma-difference criteria, keeps every detected stroke and fills enclosed interiors. Weak signal is measured for review and the original annotated frame is shown in the preview. Color thresholds can miss faint strokes, and filling enclosed interiors can misinterpret an outline. Small components, empty masks, ROI-boundary contact and repeated imagery are flagged for review. Sampled frames with no annotation evidence should remain unlabeled until adjudicated. Negative examples require a separate confirmed-negative policy.

## Review and export

- Use extraction.csv as the traceability report. It contains both frame indices, alignment quality, annotation flags and checksums. In previews/, compare the original, the annotated frame and the mask overlay at the same locations. Inspect native PNGs when the preview is too small to judge a boundary. Prioritize ambiguous matches, weak color, tiny components, ROI-boundary contact and similar neighboring frames.
- Complete review.csv. Use approve for a matching, complete mask, or reject and record why. Enter the reviewer for each completed decision. Leave uncertain candidates pending. A technical QC pass does not establish anatomical or clinical correctness.
- To use a manually corrected binary mask, save a single-channel 8-bit PNG with values 0 and 255 under corrected_masks/ with the same sample basename. Use approve_corrected, enter the reviewer and notes, and set mask_sha256 to the corrected mask hash. On Windows, get it with (Get-FileHash -Algorithm SHA256 path-to-mask).Hash.ToLowerInvariant(). The generated original mask and its checksum stay in extraction.csv.
- Complete groups.csv using pseudonymous patient IDs supplied by the data custodian. Assign every acquisition from the same patient to one split. Use train, val or test and keep the assignment fixed. With six pairs, establish how many independent patients and how much anatomical diversity are available before treating a split as representative. If only acquisition IDs exist, gather patient linkage or independently establish that acquisitions come from distinct patients before submitting patient assignments. Empirical evidence on correlated medical images supports group-level splitting. [OCT leakage study](https://pubmed.ncbi.nlm.nih.gov/36138025/)
- Run the export after signed approvals and confirmed patient assignments are available.

      .venv/Scripts/python.exe -B scripts/prepare_dataset.py export group-a-new group-a-dataset --size 512

- The exporter checks approved-file hashes and preview integrity, rejects empty masks and substantial green in the input ROI, and requires all three splits. The duplicate check rejects exact repeats after input preprocessing and flags likely cross-split repeats through thumbnail comparison by blocking export. This heuristic can miss transformed duplicates. Recent same-video similarity flags help reviewers choose representative frames, especially when the labels of similar images disagree. Review overlays outside the ROI and any identifiers or graphical interface content in the full input.

A successful export contains train/, val/ and test/ with images/ and masks/, plus manifest.csv, dispositions.csv and summary.json. The dispositions retain undecided, rejected and accepted rows. Export writes to a staging directory and verifies the PNGs before publishing the dataset directory. Use a new output name if a previous export attempt left a partial directory.

## Model input contract

- Candidate files retain native geometry. Export defaults to 512 × 512 grayscale, aspect-ratio-preserving resize and zero padding. Images use area interpolation for downsampling and linear interpolation for upsampling. Masks use nearest-neighbor interpolation. Export blocks if any connected component disappears. This check detects total component loss and reviewers should still examine the resized boundaries of the smallest structures.
- Use float32 grayscale divided by 255 during input loading. The PNG stores the original 8-bit range. The manifest stores the content rectangle so padding can be excluded from evaluation and the model output mapped back to the source coordinates. Android preprocessing should use the same geometry and normalization. Verify crop policy against the app's expected ultrasound input before committing to deployment.
- Masks store integer IDs 0 for background and 1 for the reviewed foreground depicted by green. Green alone does not distinguish nerves, vessels and muscles. A future multiclass run needs source labels with explicit anatomy IDs and a class vocabulary. The manifest, PNG representation, paired geometry and nearest-neighbor interpolation can carry those IDs. Update the source mask validation, encoder and class-specific component checks when those annotations arrive.
- Keep augmentation out of the stored dataset and validation/test transforms. For future training, assess synchronized small rotations and translations with nearest-neighbor masks, and modest image-only gain shifts. Confirm clinically meaningful orientation before flips and avoid strong blur or deformation that removes thin structures.

## Active scripts

- scripts/config.py defines video paths, frame sampling, color thresholds and ultrasound regions.
- scripts/prepare_dataset.py extracts review candidates and exports approved training pairs.
- scripts/check_prepare_dataset.py verifies candidate files and exercises export.

The six configured annotated video pairs are the inputs to the active workflow. Associate the other raw files with verified annotations and acquisition metadata before adding them as labeled samples.

## Results from the supplied videos

The run in data/06_dataset/runs/group-a-reviewed-candidates sampled 291 frames across the six configured pairs. It recorded 291 pending reviews, zero alignment rejections and zero approvals. Of the pending rows, 21 have empty candidate masks, seven have ambiguous alignment and two are recent near-duplicate candidates. The flags can overlap. The local frame search selected a one-frame offset once. The annotated exports each decoded four or five fewer frames than their originals, with decoded counts matching the corresponding video metadata.

The legacy audit verified the structure of 278 V1 pairs and 56 V2 pairs. Of those, 102 V1 and one V2 pairs have mask-size or component flags. These audits establish file and encoding integrity for the pairs. The source-frame correspondence and anatomical accuracy of the legacy labels still require separate review.

No real dataset export has been published. The real source run lacks signed label decisions and confirmed patient assignments. Synthetic fixtures exercise three-way export and patient-group enforcement.

To repeat one source extraction and compare the full report rows and PNG checksums on the same system, run:

    .venv/Scripts/python.exe -B scripts/check_prepare_dataset.py --run group-a-reviewed-candidates --reproduce

The historical V1/V2 PNG outputs were removed after this audit. The saved audit reports document the earlier results.

## Video-level nerve pilot

The doctor confirmed the green markup represents nerves. This pilot uses only nonempty masks with no automated extraction flags and leaves the signed review sheet untouched. Every source video stays in one split. Patient overlap is unknown, so report any evaluation as held-out-video performance.

    .venv/Scripts/python.exe -B scripts/prepare_dataset.py export-pilot group-a-reviewed-candidates group-a-pilot-new --val-video Image010 --test-video Image012

The existing group-a-pilot export contains 123 training, 18 validation and 19 test pairs at 512 × 512. Image010 went to validation and Image012 to test because they gave similarly sized holdouts. The manifest identifies labels as provisional and the summary records all six video assignments.

## Screenshot-annotated videos

    .venv/Scripts/python.exe -B scripts/track_screenshot_masks.py group-b-new

The script registers each screenshot to its associated video using local image features and grayscale correlation. It rasterizes red outlines from the confidently matched screenshots and uses bidirectional optical-flow checks to track them up to 30 frames in either direction. A tracked frame is sampled every five frames while appearance and geometry checks pass. Masks use a half-resolution tracking grid and are saved at the original video dimensions.

The group-b-screenshots run contains 24 screenshot match decisions and 52 candidate pairs, including 13 screenshot matches and 39 tracked masks. Open review.csv to start with the direct screenshot matches. The red outlines and the accuracy of the transferred masks require visual review. The existing group-a-pilot dataset is independent of this run.

The existing group-a-pilot was extended with screenshot-derived training pairs using:

    .venv/Scripts/python.exe -B scripts/extend_pilot.py group-a-pilot group-b-screenshots

At 512 × 512, 40 of the 52 new pairs passed the resize and duplicate checks. The other 12 lost at least one connected mask component during resizing and remain in the screenshot review set. The updated pilot contains 163 training, 18 validation and 19 test pairs. Validation and test files were preserved.

## Small contour gaps

The shared contour-fill routine tests a local closing operation separately on each connected stroke. It can bridge short breaks of up to four pixels on the extraction grid, then fills the newly enclosed region. This step cannot join distinct stroke components. Wider openings and marks without a recoverable loop can remain stroke-only. Group A adds the small_contour_gap_repaired flag. The screenshot match report records the same flag for its source anchors.

The gap-review reruns are group-a-gap-review and group-b-gap-review. Compare their previews with the source annotation before accepting an inferred interior. The existing group-a-pilot is preserved as the prior export.

The pilot was subsequently updated in place with scripts/repair_pilot_contours.py. The fragmented-outline fill recovers enclosed space after connecting nearby pixel fragments, then restores the boundary scale. At 512 × 512 it changed 84 provisional masks. See contour_repairs.csv in group-a-pilot for the per-sample changes. Split assignments stayed the same, and validation and test mask checksums can differ from the earlier pilot. Remaining outlines without enough boundary evidence still need a corrected contour.

## Filled masks in the current folders

The active candidate folders, both gap-review folders, and the pilot were updated in place. The fill algorithm connects nearby fragments and fills the area they enclose. If the boundary still has an opening, it can approximate a closed polygon around fragments that form a two-dimensional outline. Isolated marks do not supply a polygon. The fills are provisional inferences from the markup. Each updated run has an outline_repairs.csv file with mask checksums before and after the change. Candidate previews and unsigned review files were updated to match.

The native candidate masks use intensity values 0 and 255. The pilot masks contain class IDs 0 and 1, so a normal image viewer may display them as nearly black. Use the candidate previews to see the filled overlay. Reopen any image tab that still displays an earlier mask.

## Training near-duplicate pass

scripts/deduplicate_training.py compares training frames within each video using the unpadded image area, SSIM, active-pixel intensity difference and mask overlap. It keeps a matching representative, favoring a direct screenshot over tracking and retaining both samples when comparable images have materially different masks.

The pilot has 156 training, 18 validation and 19 test pairs after removing seven training near-duplicates. Six comparisons with mask disagreements remain in training and are recorded for review in group-a-pilot/training_deduplication.csv. The removed pairs remain available in the original candidate runs. Validation and test were carried forward without modifications.
