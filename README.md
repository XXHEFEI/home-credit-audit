# Auditing the Home Credit risk model

DS-UA 202 · Responsible Data Science · Fall 2026

Charlie He, Jingyu Li, Melody Zuo, and Abby Fang

We audited the domain-feature LightGBM model from Will Koehrsen’s public Home Credit Default Risk notebook. We used out-of-fold scores for 307,511 labeled applications to measure who would be flagged under a simulated extra-review policy. At the top-10% cutoff, the false-positive rate was 11.79% for applicants recorded as M and 5.90% for those recorded as F. Removing the three external scores widened that gap to 8.55 percentage points at the same review capacity.

## Final submission · December 18

| Deliverable | File |
| --- | --- |
| Final report | [Home_Credit_Audit_Final_Report.pdf](03_final/Home_Credit_Audit_Final_Report.pdf) |
| Audit notebook | [home_credit_baseline_local.ipynb](03_final/home_credit_baseline_local.ipynb) |
| Final presentation slides | [NYU_CAS_Home_Credit_Audit_Presentation (1).pdf](03_final/NYU_CAS_Home_Credit_Audit_Presentation%20%281%29.pdf) |
| Presentation video | [FinalPre.MOV](03_final/FinalPre.MOV) |

The notebook’s **Final report audit** section contains the subgroup analysis, threshold sensitivity and bootstrap intervals, external-score ablation, calibration, and seed sensitivity. Saved results are available in [audit_outputs](audit_outputs/), including the [model comparison](audit_outputs/final_model_comparison.csv), [age-by-gender metrics](audit_outputs/final_age_gender_metrics.csv), [calibration](audit_outputs/final_gender_calibration.csv), and [seed comparison](audit_outputs/final_seed_stability.csv).

## Earlier milestones

| Milestone | Materials |
| --- | --- |
| Proposal · October 14 | [Proposal PDF](01_proposal/HCDR_proposal.pdf) |
| Part 1 · November 20 presentation and November 24 draft | [Lab presentation slides](02_part_1/NYU_CAS_Home_Credit_Audit_Presentation.pdf), [draft report PDF](02_part_1/Home_Credit_Audit_Draft_submit_pdf.pdf), and [draft notebook and data archive](02_part_1/Home_Credit_Notebook_and_Data.zip) |

## Reproduce the audit

From the repository root, install the dependencies with `python -m pip install -r requirements.txt` and launch `jupyter lab`. Open the final notebook and run cell 2. It locates and extracts the [data archive](data/application_data.zip). Keep `data/` and `audit_outputs/` beside each other at the repository root.

For Colab, put `application_data.zip` in `/content/data/` and the [baseline scores](audit_outputs/oof_lgb_domain_features.csv) and [ablation scores](audit_outputs/oof_lgb_without_external_scores.csv) in `/content/audit_outputs/`. If using Drive, keep the same sibling directory layout and set `DATA_DIR_OVERRIDE` in cell 2 to the absolute path of the data directory.

After cell 2, run from **Subgroup results at shared cutoffs** through **Calibration by recorded gender** to recompute the seed-50 results using the saved scores. To retrain both models and recompute the seed comparison, follow the **Reproduce the models** instructions at the start of the final audit section.

## Sources

- Home Credit Group, [Home Credit Default Risk competition data](https://www.kaggle.com/competitions/home-credit-default-risk).
- Will Koehrsen, [Start Here: A Gentle Introduction](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction), version 17. [Archived source notebook](original/start-here-a-gentle-introduction_v17.ipynb).
