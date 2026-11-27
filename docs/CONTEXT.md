# EECS 453 Project — Working Context

Saved Nov 14, 2026. Summary of the planning session for the project proposal.

## Files in this directory
- `Proposal_Guideline.pdf`: assignment rubric (1 page of text + 1 page for figures/tables/references).
- `Proposal Document.pdf`: original rough outline.
- `proposal.tex` / `proposal.pdf`: current proposal draft (compiles to exactly 2 pages with `tectonic proposal.tex`).

## Team
Aiden Wenzel and Tony Valencia (group size 2).

## Decisions made
| Question | Decision |
|---|---|
| Framing | Embedded / efficiency: accuracy vs. model cost |
| Core comparison | Classical models on cheap hand-crafted features vs. small CNNs on raw I/Q |
| Hardware | Laptop proxies only (params, model size, MACs, CPU latency); no real deployment |
| Compression | int8 quantization only as a stretch goal |
| Work split | Pair-program, alternate who leads each milestone |
| Compute | Laptops (CPU / Apple Silicon), Colab as fallback |
| Timeline | Final due early December (exact date still TODO) |
| Format | LaTeX |

## Project summary
**Title:** Accuracy vs. Cost: Lightweight Automatic Modulation Classification for Embedded Receivers

**Dataset:** RadioML 2016.10A (DeepSig, synthetic, GNU Radio). 220,000 examples = 11 modulations
(8 digital: BPSK, QPSK, 8PSK, QAM16, QAM64, BFSK, CPFSK, PAM4; 3 analog: WBFM, AM-SSB, AM-DSB)
× 20 SNRs (−20 to +18 dB, 2 dB steps) × 1,000 examples, each 2×128 I/Q samples.

**Track A (classical):** ~20–30 features per example: instantaneous amplitude/phase/frequency statistics
plus normalized higher-order cumulants (|C40|, |C42|, |C63|, ...). Models: multinomial logistic
regression, RBF SVM, k-NN, random forest / gradient-boosted trees.

**Track B (neural):** reproduce the O'Shea et al. 2016 CNN baseline, then compact 1D CNNs (global average
pooling instead of large dense layers), sweeping width/depth over ~10^3–10^6 parameters.

**Stretch:** int8 post-training quantization; hybrid CNN taking cumulants + I/Q.

**Evaluation:** fixed 60/20/20 split stratified by modulation and SNR.
- Accuracy: overall, accuracy vs. SNR curves, mean accuracy for SNR ≥ 0 dB, macro-F1, confusion matrices at high SNR.
- Cost: parameter count, model size (KB), MACs per example (including feature extraction), median per-example CPU latency.
- Main result: accuracy-vs-cost Pareto frontier.

**Why non-trivial:** accuracy collapses at low SNR; QAM16/QAM64 and WBFM/AM-DSB are hard to tell apart;
the "best" model depends on the embedded budget.

Note: the original outline said time-domain classification would be "very hard." That's not accurate,
since CNNs on raw I/Q are the standard approach (O'Shea 2016), so the framing was changed.

## Milestones (Table 1 in proposal)
1. Nov 21: data loader, splits, visualizations, feature extraction, classical model results
2. Nov 28: baseline CNN reproduced; accuracy-vs-SNR curves and confusion matrices for both tracks
3. Dec 3: compact-CNN sweep, cost benchmarking harness, Pareto plot
4. Dec 5: (stretch) quantization, hybrid model
5. TODO: final report due date

Tentative ownership: Tony leads feature extraction and cost benchmarking; Aiden leads the baseline CNN
and compact-CNN sweep. Classical models, analysis, and writing are shared.

## Contingencies
- Slow training: restrict to SNR ≥ −10 dB, fewer epochs, or Colab.
- Weak classical results: still a valid trade-off point; add features or report the gap.
- Noisy latency: report medians; rely on params/MACs.
- Out of time: Milestones 1–2 alone are a complete result.

## References (as cited in proposal)
1. O'Shea, Corgan, Clancy, "Convolutional radio modulation recognition networks," EANN 2016. Dataset: https://www.deepsig.ai/datasets/ (neural baseline)
2. Al-Nuaimi et al., "Performance of feature-based techniques for automatic digital modulation recognition and classification—A review," Electronics 8(12):1407, 2019. https://www.mdpi.com/2079-9292/8/12/1407 (defines Track A features)
3. Liu, Li, Jin, Leong, "Wireless signal representation techniques for automatic modulation classification," IEEE Access 10, 2022. https://phwl.org/assets/papers/amc_access22.pdf (higher-order statistics are competitive at low inference cost; hardware implementations rarely reported, which motivates our angle; open-source library: https://github.com/louisinhit/AMC_preprocess)
4. Kaggle RadioML 2016.10A mirror + notebooks: https://www.kaggle.com/datasets/nolasthitnotomorrow/radioml2016-deepsigcom
5. Harper, Thornton, Larson, "Automatic modulation classification with deep neural networks," Electronics 12(18):3962, 2023. https://www.mdpi.com/2079-9292/12/18/3962 (CNN ablations on RadioML 2018.01A; accuracy only, not size)
6. Guo, Gao, Cong, Yang, "Robust automatic modulation classification under noise mismatch," EURASIP J. Adv. Signal Process., 2023. https://link.springer.com/article/10.1186/s13634-023-01036-9 (large image-based GoogLeNet; the high-cost contrast)

## Open TODOs
- [ ] Fill in final due date in Table 1; adjust milestone dates if needed.
- [ ] Confirm Tony/Aiden ownership split.
- [ ] Reword the draft in our own voice (rubric forbids copy-paste). Page 1 is full, so additions need cuts.
- [ ] Optional: add a figure on page 2 (example I/Q / constellation plots per modulation at high vs. low SNR); needs the dataset downloaded first.
