# Final report: changes from report v2

**Base:** `report_v2/submission/` (the version the reviewers saw: purple/blue draft marks and notes already switched off). `report_v2/` is untouched.
**Build:** `latexmk -pdf main.tex` in this folder.
**Colors:** **blue** = new or rewritten compared with v2 (`\chg{}` and `chgblock`, defined in `main.tex`). **Red** = still to do (`\todo{}`). To switch the blue off for submission, add `\renewcommand{\chg}[1]{#1}\renewenvironment{chgblock}{}{}` to `main.tex`.
**Length:** core text ends on page 10, references start on page 11 (v2: references on page 10); 18 pages in total with the appendix.

## Done (blue in the PDF)

| Where | Change | Answers |
|---|---|---|
| Abstract | One blue sentence on the control (refusal fine-tuning alone improves robustness; additional analyses show obfuscation strengthens it). Details are in §5.5 and §5.6. | R4, R3, R2 |
| Intro | The focal attack is named as a simplified version (midpoint attack); contribution (ii) has one blue sentence with the control result. | R4, R3 |
| Intro, contributions | Adds the same framing and a pointer to the refusal-weight curves. The paragraph that repeated the abstract is cut to one sentence (not blue; deletions cannot be marked). | R4, R1 (repetition) |
| §5 Results, roadmap | Shortened. | R1 |
| §5.1 Table 1 | The control is labelled "Control" instead of "λ = 0" in the rows and the caption. Numbers are unchanged. | R4 || §5.3 Held-out | Adds held-out full-reply refusal after the midpoint attack: fine-tuned 87.4% HarmBench, 86.0% JailbreakBench (from `report_v1/held-out-refusal-before-after` on origin/main), original 6.9%, 6.5%. The control's numbers moved to §5.5. | R3, R2 |
| Review fixes | After three independent reviews: §5.2 subsection title and §5.4 say "midpoint attack", and §5.2 points to the control; "leaves room" became "supplies a larger score margin"; the Discussion wording on the control and on separability is softer; the control's Arditi direction is given as residual index 11 (layer 10); the filter counts say they overlap; the A.2 table caption names the refusal metric; A.4 says "about 0.2 minutes" and no longer mentions a T4 (the records show A100-40GB and H200 only). | review |
| §5.4 | Fig. 3 and Fig. 4 are stacked as in v2. | R3 (layout), R1 |
| §5.5 Control | The control's held-out refusal and benign behavior are in the same paragraph, after the interpretation of the scores. | R4 |
| §5.6 Stronger attacks | New paragraph and Table 7 (appendix A.7): the control against the logistic probe, the original model's direction and Arditi's rule, plus held-out full replies with the original model's direction removed (54.7% / 62.4% vs 19.5% / 14.0%). Replaces "we did not run the control against Arditi's attack". | R2, R3, R4 |
| §6 Discussion | One sentence tying the second effect to the stronger attacks and to the refusal-weight result. Limitations updated. | R4, R5 |
| Appendix A.2 | Renamed "Sensitivity to the training settings". New table of end-of-training validation results for the seeds, lambda_max (0.1, 0.3, 3), alpha (0.5, 2) and beta (0, 0.1), read from the `summary.json` files; training curves for seeds 0 to 3 (Fig. 7) and beta (Fig. 8). With beta = 0 the gap still falls but harmful-prompt refusal collapses, so the refusal loss is needed. New "Choice of values" paragraph under Table 2 in A.1. | R1, R3 |
| Appendix | Table 7 (control vs fine-tuned under each attack) is in A.7, after the table of attack variants, to keep the core within 10 pages. | |

**Dropped on purpose:** no general capability benchmark. Retention is reported with KL, perplexity and harmless refusal. No before/after bar figure of the three models: Table 1 has the same numbers.

## Still to do (red `\todo` in the PDF, or not started)

1. **Attacks and evaluations of seeds 1 to 3 and the lambda, alpha and beta sweeps** (not flagged in the PDF any more; the appendix shows training curves only). Only training logs and curves exist so far (`run_config.py --batch seeds`, then `summarize_runs.py`). Until then error bars cover prompts, not seeds.
2. **Why k = 4 and why the other values were chosen.** The paragraph says they are the training code defaults and that k = 4 follows Arditi et al. (last 20% of layers). If a teammate remembers a pilot run or a reason, add it. A k sweep (0, 2, 4, 8) is planned in the code comments but has no runs.
3. **Last four layers.** Block-limited attacks exist in the branch but have no results; the limitations paragraph no longer mentions it.

## Things to check

- §4.1 says 368 of 410 harmful training prompts were kept; `training_prompts.json` flags 369. Check which is right.
- The refusal-weight curves use a phrase match on 32 generated tokens (figure footnote), not the first-token score.
- The repository link in the intro (`mishbot/class-mean-obfuscation`) has a comment saying the repository was renamed from `cs182-project`; the remote is `mishbot/cs182-project`. Confirm the public name.
- Reviews written before course staff updated the submission were ignored where they asked for a GitHub link or error bars.

## Git

`git fetch --all --prune` was run. Nothing was pulled or merged, so the local branch `report-v2-submission` is unchanged. `final_report/` is a new untracked folder.
