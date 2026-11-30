# Model Risk & Responsible ML: UCI Adult

Reproducible audit of risk, calibration and fairness applied to the [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) dataset. The project organizes data, models, probabilities, thresholds and group differences into a single, traceable, risk-oriented protocol.

The goal is not to produce a model for real decisions. The goal is to show how a responsible evaluation separates development from testing, communicates uncertainty and honestly limits what the data allow one to conclude.

## Scope and evidence

**Can support:** responsible model-risk review and reproducible evidence about calibration, groups and uncertainty.

**Does not support:** credit, employment or benefit decisions, production authorization, or causal fairness claims.

**Engineering surface:** reusable `src/` audit/report modules and contract tests; this project is an audit artifact, not a serving API.

**Governance layer:** [Executive report](https://eniorubens.github.io/enioRubens_dataScienceProjects/ModelRisk_ResponsibleML/) documents calibration, fairness, uncertainty and the final-test boundary.

## Summary of results

The protocol selected a `HistGradientBoosting` model with a Platt calibrator and threshold `0.31`. On the frozen official test set:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9233 |
| PR-AUC | 0.8170 |
| Brier | 0.0903 |
| Precision | 0.6330 |
| Recall / TPR | 0.8138 |
| F1 | 0.7121 |

The result is exploratory, `production_eligible=false`, and must not be used for credit, employment, benefits or screening.

## How to read the project

- [Executive report EN-US](site/en.html)
- [Executive report PT-BR](site/index.html)
- [Notebook 07: practical application EN-US](en-US/07_practical_model_application.ipynb)
- [Notebook 07: practical application PT-BR](pt-BR/07_aplicacao_pratica_modelo.ipynb)
- [Technical note on the Wilson interval](docs/wilson_interval_reference.md)
- [Threshold selection protocol](docs/threshold_selection_protocol.md)
- [Model card EN-US](docs/model_card_en-US.md)
- [Model card PT-BR](docs/model_card_pt-BR.md)

## Structure

```text
pt-BR/                 canonical notebook narrative
en-US/                 English mirror
src/                   reusable logic and artifact generation
tests/                 contract and invariant test suite
data/processed/        contracts, metrics, audits and aggregated figures
docs/                   methodological notes and model cards
site/                   static executive report for GitHub Pages
```

Notebook 07 demonstrates applying the estimator to one row of the official test set. The Wilson interval is not applied to that row; it is used for the observed binary proportion in the `sex = Female` group, compared with the group's mean calibrated probability.

## Reproduction

The environment is declared in `environment.yml`.

```powershell
conda env create -f environment.yml
conda activate modelrisk-responsibleml
python -m unittest -v tests/test_project_contracts.py
```

To reproduce the data, download UCI Adult from the official source and extract the files into `data/raw/adult_uci/`. The raw file is not versioned in the repository; the contract records its provenance and the expected fingerprint.

## Protocol and limitations

- The official test set has 16,281 rows and is reserved for the final evaluation.
- `sex` and `race` are not used as direct predictors, but proxies remain documented.
- The duplicate policy uses an exact signature of the predictors, keeps the source rows and records 26 signatures repeated between training and test, with 3 keys whose target disagrees.
- UCI Adult is historical and derives from the 1994 United States census.
- The Wilson interval describes the uncertainty of an observed binomial proportion; it is not an individual confidence interval and does not incorporate all of the protocol's variation.

## Publication status

The project is published in [eniorubens/enioRubens_dataScienceProjects](https://github.com/eniorubens/enioRubens_dataScienceProjects) under the [MIT](LICENSE) license. The executive report is prepared for publication through GitHub Pages from the `site/` folder.

## Author and responsibility

Author: Enio Rubens, Data Science and Analytics.

This portfolio was developed with the support of generative AI tools: Claude and Claude Code (Anthropic), Codex and ChatGPT (OpenAI), Google Antigravity, GitHub Copilot and Llama (Meta). Methodological decisions, result interpretation and final approval remained with the author, who is responsible for every published claim.
