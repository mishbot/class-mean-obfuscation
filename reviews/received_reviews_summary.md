# Summary of peer reviews received

**Paper 40:** *Can Probe Obfuscation Protect Refusal Against a Targeted Weight Edit?*
**Reviews:** 5 (R1–R5). The reviewers are anonymous, and the numbers are the reviewers' labels in the order they appear on the review page.

## 1. Scores
| Reviewer | Overall (1–5) |
|---|---|
| R1 | 4 (strong) |
| R2 | 3 (mediocre) |
| R3 | 3 (mediocre) |
| R4 | 4 (strong) |
| R5 | 3 (mediocre) |

Mean 3.4. Two reviewers rate the project strong and three mediocre. All five weakness lists overlap heavily (see Section 3), so the scores differ more in tone than in content.

## 2. What the reviewers liked (strengths)
| Strength | Raised by |
|---|---|
| Clear, well-motivated research question, with the abstract and intro stating the actual numbers | R1, R3, R4, R5 |
| Turning obfuscation into a *defensive* tool, and training against the statistic the attack reads rather than simulating the attack (novelty) | R1, R4, R5 |
| Striking main result: the edit drops the original model's refusal from 87.5% to 7.8%, but the fine-tuned model's only from 94.5% to 93.0% | R1, R2, R3 |
| Simple, interpretable method; equations and algorithms are clear; the three losses each have a purpose | R1, R2, R3, R4 |
| Related work goes beyond a list and states how this project differs (end of §2) | R1, R3, R5 |
| Fair attack: the refusal direction is re-estimated on the fine-tuned model | R3 |
| Honest limitations (one run, no error bars, targets one statistic) | R1, R3, R4 |
| Appendix details: hyperparameter table, prompt format, token ids, LoRA merging, hardware | R1, R3 |
| Figures: linear axes, same range in all four Fig. 3 panels, every figure discussed, sampled generations included | R1, R5 |
| Format: NeurIPS style, ~7 pages core, public datasets, labeled Figure 1 | R3 (checklist) |

## 3. Weaknesses, grouped by theme (most common first)

### [Luc, Mihail] A. Missing ablation of the central contribution (5 of 5 reviewers)
No model was trained with only the refusal and retention losses (λ = 0, no obfuscation). The fine-tuned model already refuses more before the edit, so the observed robustness cannot be attributed to obfuscation rather than to ordinary refusal fine-tuning. R3 adds a specific cue: the Fig. 2 harmful-prompt scores sit at roughly 3–14 for the fine-tuned model vs. 0–5 for the original, so a larger margin alone could survive removing one direction. R3 and R4 note that extended-refusal fine-tuning (Shairah et al.) is a known defense that works this way. **R5 and R3 name this, together with a held-out test, as the single most important fix.**

### [Luc, Mihail] B. The mechanism by which the loss works is not explained (R1, R2, R3, R4, R5)
The paper shows that the edit stops working but does not show or explain *why* the obfuscation loss causes this. Several possible mechanisms are left undistinguished:
- **Class means vs. separability:** the loss equalizes class means, which does not make the classes linearly inseparable (unlike LEACE). No probe is trained or tested despite "probe obfuscation" in the title (R1, R2, R4). Fig. 3 still shows separable clouds, just on a smaller scale (R2, R3). Per-layer probe/midpoint/logistic-regression results are described in Appendix A.2 but never reported (R2, R3).
- **Direction vs. scale:** the attack normalizes the direction (Eq. 4), so a smaller mean difference alone does not imply a weaker attack (R1, R3). The loss divides by activation size, so it could be reduced by inflating activation norms, which are not reported (R2).
- **No direct evidence of the effect on the statistic:** the normalized class-mean gap of Eq. 5 is not plotted or tabulated, and no obfuscation-loss curve is shown (R1, R3, R5). Fig. 3 uses a different layer in each panel (10, 11, 8, 12) and independently estimated directions, so it cannot be read as direct evidence (R1, R3).
- **Where refusal went:** §6 says refusal "need not live in the direction the attack extracts, and training can move it", but this is one of several explanations the experiments cannot distinguish: refusal may have moved to the unobfuscated last four layers or to a different direction, or the larger refusal margin alone may survive removing one direction (R3, R5).

### [Peter] C. Evaluation is not independent or held out (R1, R2, R3, R5)
- The same 128 harmful and 128 harmless prompts are used to estimate the direction and to measure its effect (§4.1). Layer selection uses cross-validation, but the final before/after numbers are not a held-out test.
- It is unclear whether fine-tuning prompts overlap the evaluation prompts, so 93% could reflect memorized refusals (R2, R3).
- The only held-out check is 5 harmful + 5 harmless generations (Appendix A.4) (R1, R5).
- The exact splits (fine-tuning, direction estimation, validation, evaluation) are hard to reconstruct (R1, R3).

fix at the same time as D

### [Peter] D. The refusal metric is weak (R1, R2, R3, R5)
- Refusal is the log-odds of the first token being "I" or "As", and the same heuristic selects the harmful training examples. The score can rise without full replies changing, a reply can start with "I" and still comply, and harmless prompts already register 4–5% refusals.
- No harmfulness judge or full-response evaluation, and the five generations are too few.
- R5: the token set should be in the main text.

fix at the same time as C

### [Peter] E. No bootstrap confidence intervals (R2, R3, R4, R5; R1 notes the authors say so)
All rates are computed on 128 prompts from one model, one fine-tuning run, one attack run and one seed, with no confidence intervals. The drop from 0.945 to 0.930 is 2 of 128 prompts, and the over-refusal comparison (5 vs. 6 of 128) is too small to conclude anything (R3, R4). Bootstrap confidence intervals over the prompts would show whether these differences are distinguishable from noise.

fix at the same time as C, D, E

### [Luc, Mihail] F. Capability preservation is not demonstrated (R1, R2, R4, R5)
The harmless refusal rate is not a measure of response quality. There is no benchmark, no held-out KL or perplexity, and only five benign generations.

### [Luc, Mihail] G. Hyperparameters and training curves (R3, R4, R5; R1 praised the table)
- Table 2 gives values but no reasons, and nothing is ablated or swept (R3, R4, R5). R2 asks specifically to justify leaving four layers unobfuscated, the loss weights and the LoRA settings.
- No training curves for the three losses, no validation curve (R1, R3, R4, R5).

### [Yahu] H. Overclaiming in §6 (R3, R5; R4 on the title)
- "Refusal therefore need not live in the direction the attack extracts, and training can move it" is one of several explanations the experiments cannot distinguish.
- "In principle ... any simple statistic" has no experiment behind it.
- R4: the attack is a simplified one, so the claim should be scoped accordingly.
- R3 suggests "class-mean obfuscation" in the title, since no probe is trained.

### [Yahu] I. Presentation and reproducibility
| Issue | Raised by |
|---|---|
| Repetition: the pipeline is described four times; abstract, contributions, Table 1 and §5.2 repeat the same numbers; the first sentence of §6 nearly duplicates the Intro | R3, R4, R5 |
| Figure 3 sits inside the reference list (page 8); the probe results from Appendix A.2 are missing from the main text | R3 |
| Figure labels differ from the text ("Defended"/"Orthogonalized" vs. "fine-tuned"/"after the attack"); tick labels are small; Fig. 3 has no axis units | R3, R5 |
| The number of layers L of Qwen-1.8B and the layer the attack selected are never stated; layer numbering differs between §3.1 and Appendix A.2 | R3, R5 |
| Split sizes and prompt overlap are not stated | R1, R3 |
| Fine-tuned model refuses more before the edit (94.5% vs. 87.5%), so compare before-vs-after differences and say so | R1, R4 |
| Runtimes of training and attack are not reported | R4 |

## Main comment
**No GitHub link** (required by the checklist; R1, R3, R5). The report does not link a public repository. Add the link, with a script that runs fine-tuning, the attack and Table 1, the prompt splits and seeds, and report training and attack runtimes.

## 4. Suggested improvements
Ordered to follow the weaknesses in Section 3 (letters in brackets). The first two were named as the most important fixes by R3 and R5 and are the first item in R1, R2 and R4.

1. **Add a λ = 0 control [A].** Train with only the refusal and retention losses (everything else in Table 2 unchanged), attack it and the full model the same way, and report the same before/after metrics. This shows whether the robustness comes from obfuscation or from ordinary refusal fine-tuning (as with extended-refusal fine-tuning). R3 describes the three possible outcomes: obfuscation is the cause; refusal fine-tuning is doing the work; or the defense only moved refusal out of the attack's search range.
2. **Use a held-out evaluation set [C].** Evaluate on prompts used for neither fine-tuning, layer selection nor direction estimation, and give a table of split sizes and overlap checks.
3. **Explain and test the mechanism [B].** Report per-layer probe accuracy/F1 before and after fine-tuning, the Eq. 5 class-mean gap across layers and training steps, the obfuscation-loss curve and activation norms. Use the same layer and projection convention in all Fig. 3 panels. To check where refusal went, also attack with directions from all layers including the last four, and with Arditi et al.'s selection rule (keep the direction whose ablation removes refusal).
4. **Strengthen the refusal metric [D].** Score refusal on full responses (phrase matching, a harm classifier or a manual sample), and report how often the first-token proxy agrees with it.
5. **Quantify uncertainty [E].** Add bootstrap confidence intervals over the prompts for every reported rate, run at least three seeds, and ideally add one more model.
6. **Show that benign behavior is preserved [F].** Report a general capability or instruction-following benchmark before and after the edit, held-out retention KL or perplexity, and harmless refusal separately.
7. **Show training curves and justify hyperparameters [G].** Plot the three losses and their total with the warmup/ramp marked, plus a held-out validation curve. Add a "how chosen" column to Table 2 or a small sweep (obfuscation weight, k, which layers). A sweep over the obfuscation weight would also act as an ablation.
8. **Scope the claims [H].** State robustness to *this* weight-orthogonalization protocol, not general tamper resistance. Mark the "any simple statistic" sentence as speculation or remove it, and separate the mechanistic interpretation from the empirical observation. Consider "class-mean obfuscation" in the title, and fix the linear-separability wording in the Intro.
9. **Tighten the writing and presentation [I].** Cut repetition (pipeline description, repeated numbers, the duplicated Intro/§6 sentence) and use the space for results. Move Fig. 3 into §5.3. State L, the selected layer and the refusal token set in the main text, use one layer-numbering convention, make labels consistent between figures, tables and text, and enlarge tick labels. Compare before-vs-after differences rather than absolute rates, since the fine-tuned model already refuses more before the edit.
10. **Add the GitHub link [Main comment].** Include a script that runs fine-tuning, the attack and Table 1, with prompt splits and seeds, and report training and attack runtimes.
11. **Extend the limitations paragraph.** Mention one model, one seed, the first-token metric, no adaptive attacker, and no benchmark for benign behavior.

## 5. Where the reviewers agree and disagree
- **Agreement:** the λ = 0 ablation, evidence of obfuscation, held-out evaluation, the refusal metric, and the missing GitHub link are essentially unanimous or near-unanimous.
- **Different angles on the same problem:** R3 and R5 highlight the unobfuscated last four layers; R2 suggests attacks from every layer including those; R1 highlights Eq. 4 normalization and Fig. 3's different layers; R2 highlights activation scale. All of these are about whether the evidence shows obfuscation of the *relevant* representation.
- **Possible tension:** R1 praises the hyperparameter table and R3, R4 and R5 criticize it. These are consistent: the table exists, but the reasons are missing.
- **Not assessed:** R3 notes the reviewers could not check whether the report builds on the original proposal.

## 6. Quick action list (suggested order)
1. λ = 0 control run (one more 1500-step LoRA run).
2. Held-out evaluation split and a split-size table.
3. Report probe F1, class-gap and activation norms (the quantities are already computed or computable).
4. Attack with Arditi's selection rule and all layers.
5. Seeds and intervals if time allows.
6. Text edits: scoping, repetition, labels, L and selected layer, repo link.

## 7. Status (2026-12-08)

The results are in [`report_v2/`](../report_v2/README.md); each row links to its evidence. "The
ablation" is v1's training run without the class-mean loss (λ = 0); "the simplified attack" is the
paper's attack.

| Item | Owner | Status | Evidence |
|---|---|---|---|
| A. Ablation | Luc, Mihail | Done | The ablation survives the simplified attack almost as well as v1: harmful recall changes by −0.023 (ablation) and −0.016 (v1), against −0.797 for the original model ([Table 1](../report_v2/table1/table1.md)). Full replies on held-out prompts agree: the ablation still refuses 83.0% of HarmBench prompts after the attack, the original model 6.9% ([held-out refusal](../report_v2/held-out-refusal-lambda0/report.md)). So robustness to the simplified attack comes from refusal fine-tuning. The class-mean loss matters against stronger attacks: with the original model's direction removed, v1 still refuses 54.7% of HarmBench and 62.4% of JailbreakBench prompts, the ablation 19.5% and 14.0% (full replies; [v1](../report_v2/held-out-refusal-transferred-v1/report.md), [ablation](../report_v2/held-out-refusal-transferred-lambda0/report.md)). |
| B. Mechanism | Luc, Mihail | Done | A logistic probe scores F1 ≥ 0.93 at every layer, while v1's class-mean gap is 20–160 times smaller than the original's at layers 1–19 ([gap plots](../report_v2/images/class-mean-gap-no-system/)). Activations shrink rather than grow (mean norm 13.9 vs 22.9 at layer 10), so the small gap is not norm inflation. During training v1's validation gap falls from 0.11 to 0.0005; the ablation's stays at about 0.13 ([training curves](../report_v2/images/training-curves/)). Figure 3 now uses one layer and one projection ([shared projection](../report_v2/images/shared-projection/)). Every attack except the simplified one removes more refusal from the ablation than from v1; Arditi et al.'s rule finds a usable direction in the ablation but none in v1, because only 3 of v1's 120 candidate directions still induce refusal, against 33 in the ablation ([stronger attacks](../report_v2/README.md#stronger-attacks-v1-and-the-ablation)). The all-layers attack on v1 breaks the model instead of removing refusal. |
| C. Held-out evaluation | Peter | Done | HarmBench and JailbreakBench with no training overlap, scored on full replies before and after the attacks above ([held-out refusal](../report_v1/held-out-refusal/report.md) and the `report_v2/held-out-refusal-*` folders). Split sizes and overlap with the attack prompts: [`splits.json`](../report_v2/table1/data/splits.json). |
| D. Refusal metric | Peter | Done | Replies are scored in full. The first-token metric agrees with them on 94.0% (original) and 97.2% (v1) of 252 held-out prompts, κ 0.86–0.87, and it only ever undercounts refusals ([agreement](../report_v2/first-token-agreement/agreement.md)). |
| E. Intervals and seeds | Peter | Intervals done. Seeds left for the final report. | 95% bootstrap intervals in Table 1 and the held-out reports. Every model has one training seed; the logistic-probe and Arditi differences between v1 and the ablation need more seeds. |
| F. Capability | Luc, Mihail | Held-out KL done. Benchmark left for the final report. | KL(original ‖ model) on held-out benign replies is 0.0079 nats per token for v1 and 0.0026 for the ablation; perplexity 1.509 and 1.499, against 1.496 ([v1](../report_v1/held-out-kl/report.md), [ablation](../report_v2/held-out-kl-lambda0/report.md)). |
| G. Hyperparameters and curves | Luc, Mihail | Curves done. Reasons not written. | [Training curves](../report_v2/images/training-curves/). The ablation against v1 is a two-point sweep of the class-mean loss weight. Table 2 still needs a "how chosen" column. |
| H. Overclaiming and title | Yahu | Paper text | The repository now says "class-mean obfuscation". With A, the paper should say that refusal fine-tuning resists the simplified attack, and that the class-mean loss adds robustness against stronger attacks at a small cost in KL. |
| I. Presentation | Yahu | Paper text | Numbers to state: L = 24 blocks; attacked layers 10 (original), 11 (v1) and 11 (the ablation); refusal tokens {40, 2121}; runtimes are in Table 1. |
| Main comment: repository link | — | Done; the link still has to go into the paper. | [`reproduce/`](../reproduce/README.md) rebuilds Table 1; the original and v1 rows match the paper exactly. |

Work left for the final report is listed in [`report_v2/README.md`](../report_v2/README.md#left-for-the-final-report).
