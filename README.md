# Person detection in drone thermal imagery (HIT-UAV + YOLO26)

Fine-tuned a YOLO26-nano detector to find **people** (and cars, bicycles, other vehicles) in infrared images taken by drones at 60–130 m. The motivation is drone search-and-rescue after floods in Nepal, where thermal cameras can spot people at night or through haze.

**Headline result (official test split, 579 unseen images):** Person **mAP50 = 0.922**, mAP50-95 = 0.503, with a 2.4 M-parameter model trained in 26 minutes on a free Colab GPU.

![Ground truth (left) vs predictions (right)](predictions.png)

## Results

Test set, `best.pt` (the epoch selected on the validation set). Precision and recall are reported by Ultralytics at its F1-optimal confidence threshold.

| Class | Test objects | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **Person** | 2,611 | 0.889 | 0.895 | **0.922** | **0.503** |
| Car | 1,339 | 0.936 | 0.963 | 0.976 | 0.738 |
| Bicycle | 796 | 0.896 | 0.852 | 0.908 | 0.562 |
| OtherVehicle | 34 | 0.721 | 0.685 | 0.658 | 0.502 |
| All classes | 4,780 | 0.861 | 0.849 | 0.866 | 0.576 |

OtherVehicle has only 102 training and 34 test objects, so its numbers are unreliable and pull down the "All classes" row.

### Operating point (what a rescue operator would see)

At a fixed confidence threshold of 0.25 on the test set (confusion matrix below, IoU ≥ 0.45 for a match):

- **Person recall 0.919**: 2,400 of 2,611 people found, 209 missed.
- **514 false "Person" boxes on 579 images (about 0.9 per image)**, so Person precision at this threshold is about 0.82.
- Confusions between classes are rare (e.g. 8 bicycles labelled as Person, 9 other vehicles as Car). Almost all errors are missed objects or false alarms on background.

Some of these "false alarms" are probably real but unlabelled people. Others are boxes slightly off a tiny person: with IoU below 0.45, such a box counts as both a miss and a false alarm.

![Confusion matrix, test set, confidence 0.25](confusion_matrix_test.png)

### Comparison with published results on the official HIT-UAV split (Person)

| Method | Classes trained | Person mAP50 (AP@0.5) | Person mAP50-95 |
|---|---|---|---|
| Faster R-CNN (Suo et al., 2023) | 4 | 0.755 | — |
| SSD-512 (Suo et al., 2023) | 4 | 0.856 | — |
| YOLOv8s, 3 seeds (Zhang & Su, 2026, preprint) | Person only | 0.935 | 0.516 |
| **This project: YOLO26n, 1 seed** | **4** | **0.922** | **0.503** |

Papers that re-split HIT-UAV themselves are left out, because their numbers are not comparable.

## Finding: small size hurts box precision more than detection

**Hypothesis:** the smaller a person appears (i.e. the higher the drone flies), the more often the model misses them.

Recall of test-set people, matched at IoU ≥ 0.5, confidence ≥ 0.25 (overall recall 0.918):

| Apparent size (√(w·h)) | People | Recall |
|---|---|---|
| Small (< 12 px) | 592 | 0.902 |
| Medium (12–18 px) | 1,346 | 0.919 |
| Large (> 18 px) | 673 | 0.932 |

![Recall by size](recall_by_size.png)

**Result:** the hypothesis was only weakly supported. Recall falls by just 3 points from large to small people, a gap that is borderline given the sample sizes. Even people under 12 px are found 90% of the time.

The clearer effect of size is on **localisation**: Person loses far more when the IoU threshold is tightened (mAP50 0.922 → mAP50-95 0.503) than Car does (0.976 → 0.738). For a 12 × 19 px person, a 2-pixel error already drops IoU to about 0.6, so the model *finds* tiny people but draws their boxes less precisely. This matches recent work arguing that IoU is a poor yardstick for tiny objects (Wang et al., 2021; Zhang & Su, 2026).

## Method

1. **Data:** HIT-UAV `normal_json` (2,898 thermal images, 640 × 512 px; official split 2,029 train / 290 val / 579 test), downloaded with a git sparse-checkout.
2. **Label conversion:** HIT-UAV stores COCO-style boxes `[x_top_left, y_top_left, w, h]` in pixels, under the key `"annotation"`. These were converted to YOLO format (normalised centre and size); the `DontCare` class was dropped. The dataset's own README describes the boxes as centre-based, but the data are top-left: 590 boxes would extend past the left image edge if they were centre-based. The conversion was checked numerically and visually.
3. **Training:** COCO-pretrained `yolo26n.pt` (2.39 M parameters, 5.4 GFLOPs), 50 epochs, image size 640, batch 16, default Ultralytics augmentations (mosaic switched off for the last 10 epochs). Ultralytics 8.4.236, PyTorch 2.14, one Tesla T4 in Google Colab; training took 26 minutes.
4. **Evaluation:** `best.pt` evaluated once on the official test split. Inference speed: 5.9 ms per image on the T4.

Training and validation losses fell together with no sign of overfitting. mAP50 plateaued after about 35 epochs, while mAP50-95 was still rising slightly at epoch 50 ([`results.png`](results.png)).

## Limitations

- **One training run (one seed).** Differences of about one point should not be over-interpreted.
- **The split may be optimistic.** HIT-UAV images are frames sampled from videos, and a recent preprint reports that its official train and test splits share recording sessions (Venkat & Anjali, 2026). Performance on completely new flights is likely lower.
- **Domain:** HIT-UAV shows urban scenes in China (schools, roads, car parks). The model has not been tested on rivers, floods, mountains or partly submerged people.
- **Labels:** a few visible objects appear unlabelled, which can turn correct detections into "false positives".

## Next steps

1. Evaluate with whole recording sessions held out, to measure performance on unseen flights.
2. Report recall across a range of false-alarm rates (e.g. 0.1, 0.5 and 1 false box per image), not only at one confidence threshold.
3. Compare higher input resolution (960 / 1280 px), a stride-4 detection head and tiled inference (SAHI) for small people, with 3 seeds each.
4. Test on other thermal datasets (e.g. WiSARD) to measure domain shift.

## Repository contents

| File | What it is |
|---|---|
| `HIT-UAV_Thermal_Person_Detection.ipynb` | Full pipeline with outputs: download → label conversion → training → evaluation → analysis |
| `test_metrics.json` | Test-set metrics |
| `results.png` | Training curves |
| `confusion_matrix_test.png` | Confusion matrix (test set, confidence ≥ 0.25) |
| `predictions.png` | Ground truth vs predictions on 4 test images |
| `recall_by_size.png` | Person recall by apparent size |

The dataset is not included; download it from the link below.

## References

- J. Suo et al., "HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object detection," *Scientific Data*, 2023. [arXiv:2204.03245](https://arxiv.org/abs/2204.03245) · [dataset](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset)
- T. Zhang and Z. Su, "Correctness Metric Matters: NWD-Based Calibration Loss for Tiny Person Detection in UAV Infrared Imagery," preprint, 2026. [arXiv:2611.11735](https://arxiv.org/abs/2611.11735)
- J. Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection," 2021. [arXiv:2110.13389](https://arxiv.org/abs/2110.13389)
- R. Venkat and T. Anjali, "Aerial Person Detection under Edge Constraints: Held-Out Evaluation and Edge-Ground Verification," preprint, 2026. [arXiv:2611.20127](https://arxiv.org/abs/2611.20127)
- G. Jocher et al., "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models," 2026. [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)

## Author

Karma Tenzin Sherpa, Artificial Intelligence undergraduate (Year 2), Harbin Institute of Technology. December 2026.
