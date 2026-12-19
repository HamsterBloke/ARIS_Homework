# ARIS workflow record

This artifact was assembled with the **ARIS** (Auto-claude-code-research-in-sleep) research workflow. The method, experiments, figures, and manuscript were produced in one session, but every quantitative claim in the paper is backed by a saved run artifact in results/.

## Workflow used

1. **Idea evaluation.** Alternative directions considered were (i) a larger detector with a P2 head or attention module, (ii) fixed SAHI-style slicing, and (iii) inference-time multi-resolution fusion. The first requires much more CPU training than was available; the second was tested and compared; the third was selected because it is training-free, detector-agnostic, and directly targets the scale-specialization behavior observed in the data.
2. **Technical-paper skeleton.** The seven-cell thinking template was filled before drafting: background (tiny objects in high-resolution aerial frames), limitations (fixed input resolution, no single optimal scale, confidence-naive fusion), key idea (treat resolution as a set of views and make fusion size-aware), challenges (combining boxes across scales and preserving large objects), and modules (multi-resolution views, SA-WBF, cross-view support).
3. **Evidence collection.** All experiments are local runs; no numbers are taken from literature or from model memory. The main results are in results/eval/; dataset statistics are in results/val_stats.json; latency is in results/latency.json; video counts are in results/video_stats_video1.json and results/video_stats_video2.json.
4. **Figure design.** The teaser, method overview, qualitative comparison, and video comparison were drawn specifically for the paper (vector PDFs in the manuscript package). The method diagram was drawn from scratch rather than assembled from stock icons.
5. **Pre-submission review.** A reviewer-style pass checked the logic chain, claim strength, LaTeX, and figure quality. The main fixes were: adding per-size/per-class evidence, making the small-vs-large trade-off explicit, adding the NMS/WBF and view-set ablations, adding the latency and video studies, tightening overclaims, and making the fusion equations explicit.

## ARIS skills invoked

- idea-evaluator
- tech-paper-template
- figure-designer
- paper-writer
- pre-submission-reviewer

The repository that provides these skills is:
https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep

## Claim-to-artifact map

| Paper claim | Artifact |
|---|---|
| 548 images, 29,081 boxes, 67.7% small, median area 532 px^2 | results/val_stats.json |
| Single-scale AP and size-specific AP (Figures 1c, Table 1) | results/eval/full640.json ... full1600.json |
| Slicing baseline | results/eval/tile640.json |
| Fusion rows of Table 1 | results/eval/nms4_full.json, results/eval/wbf4_full.json, results/eval/sawbf_full.json |
| Development-subset ablations (Table 2) | results/eval/*_100.json |
| CPU latency (105, 173, 276, 402 ms; 935 ms total) | results/latency.json |
| Video counts and runtime | results/video_stats_video1.json, results/video_stats_video2.json |
| Method equations and parameters | src/fuse.py |
| Base detector weights and training recipe | weights/best.pt, src/train_baseline.py, data/train300, data/val60 |

## Integrity notes

- The base detector is small and trained on a 300-image VisDrone subset. This is stated in the abstract, experiments, and limitations.
- The 100-image development subset was used to select scalar fusion hyperparameters; the paper reports both the development ablation and the full validation results.
- The two video clips have no ground-truth boxes, so the video study is a deployment/qualitative study.
- No validation image or label was used to update the detector.
