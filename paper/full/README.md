# CABLE: full paper

- `CABLE_full_paper.pdf`: the manuscript (pdfLaTeX build of the source below, as arXiv compiles it).
- `main.tex`, `refs.bib`, `main.bbl`, `figures/`: LaTeX source (compiles with pdfLaTeX; `main.bbl` is included so BibTeX is optional).
- `collect_paper_data.py`: gathers every number the paper reports from the committed result files into `paper_data.json`.
  The subject-level analysis of the 20 fresh splits also needs NeuroBOLT's per-split predictions
  (`experiments/bridge009/results/nb_preds`, downloaded from the Modal volume as described in the top-level README).
- `make_figures.py`: draws Figures 1-5 from `paper_data.json` at their printed size.
- `arxiv_abstract.txt`: plain-text abstract for the arXiv submission form.

Where each number comes from:

| Claim | Source |
|---|---|
| Fresh splits, leave-one-subject-out, ds003768 (means, paired gains, CIs, wins, p) | `experiments/bridge009/results/confirm_summary.json` |
| Fresh splits, subject-level | `paper_data.json` -> `c1b_subject_level` |
| ds003768 zero-shot | `experiments/bridge009/results/zeroshot_summary.json` |
| ds000116 | `experiments/bridge009/results/c4_summary.json` |
| Intra-scan protocol | `experiments/bridge009/results/c2_results.jsonl`; NeuroBOLT and MEL published values |
| Development ablation, nulls | `protocols/BRIDGE_009_RESULTS.md`, `experiments/bridge009/results/dev_log.jsonl` |
| Data efficiency | `experiments/bridge009/results/data_efficiency.json` |
| Oracle timing shift | `experiments/bridge009/results/shift_diag.json` |
| Per-region accuracy, within- vs cross-subject | `figures/fig_data.json` |
| fMRI to EEG, leave one subject out and controls | `experiments/reverse_controls/reverse_controls.json` |
| fMRI to EEG, network averages vs DiFuMo regions (earlier run) | `experiments/bridge008/results/reverse_nb_loso.json` |
| fMRI to EEG benchmark | `experiments/bridge010/results/b10_summary.json` |
| Reproduction and later evaluations | `FOLLOWUP.md`, `followup/` |
| Methods | `protocols/BRIDGE_009_PROTOCOL.md` (amendments A1-A12), `followup/bridge_limits/BRIDGE_010_PROTOCOL.md`, code in `experiments/` |
