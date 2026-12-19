# Pre-submission review record

The manuscript was reviewed using the ARIS pre-submission-reviewer checklist. The following issues were identified and addressed before the final build.

## Macro logic

- **Finding:** The initial story could be read as "higher resolution is better". **Fix:** The paper now explicitly centers the small-vs-large trade-off and reports both sides (Figure 1c, Table 1). The abstract, introduction, and conclusion all state that no single resolution is uniformly best.
- **Finding:** The main improvement could be attributed to simply using more views. **Fix:** Table 2 separates fusion from view configuration; the paper reports NMS, WBF, and SA-WBF on identical views, plus two-, three-, and four-view ablations.
- **Finding:** Claim strength exceeded the evidence. **Fix:** The text reports "improves" rather than "solves"; the large-object AP still below the 640-only model is disclosed in Section 4.2 and Limitations.

## Writing details

- Added a reproducibility subsection with training, inference, evaluation, and hardware details.
- Replaced vague phrases with concrete metrics and split long paragraphs.
- Clarified that the base detector is intentionally trained on a 300-image subset and that the absolute AP is correspondingly modest.

## Figures and tables

- **Finding:** The first figure needed a clearer problem statement. **Fix:** Figure 1 now combines dataset statistics, a dense example, and the size-specific AP trade-off.
- **Finding:** The method figure needed to expose the fusion mechanism. **Fix:** Figure 2 shows the multi-resolution pipeline and the actual reliability values for tiny and large objects.
- **Finding:** The qualitative results needed an apple-to-apple presentation. **Fix:** Figures 3 and 4 use the same confidence threshold for baseline and ScaleFuse; the video figure reports box counts in the titles.

## Code and artifact consistency

- All table values were cross-checked against files under results/eval/.
- README.md maps every ablation and figure to the corresponding artifact.
- The base checkpoint and training split lists are included.

## Residual limitations

- The video study has no ground-truth annotations and is intentionally described as a deployment study.
- The 100-image development subset was used for scalar hyperparameter selection; this is disclosed in the manuscript.
- The external code-hosting URL is recorded in the paper and in README.md.
