# KolektorSDD2 · Surface defect detection

[Versão em português](README.md)

[Executive report](site/en.html)

This project compares five models that classify images of industrial surfaces as defective or defect-free. The 160 × 448 px full-image CNN is the reference in a comparison that includes a texture baseline, a 96 × 256 px CNN, a MobileNetV3Small with a frozen backbone, and a strip-based CNN. The masks supply the labels and annotated areas used for error analysis. The models receive RGB images.

## Data and protocol

The dataset contains 3,335 images. Of the 2,331 images in the official training split, 1,748 were used for fitting and 583 for validation. The official test set was evaluated once under the frozen protocol and contains 1,004 images, including 110 with defects and 894 without defects. Validation set a threshold for each model to maximize recall under an experimental 5% false alarm cap. A score at or above the threshold triggers an alert. The rates in the table were observed on the test set using the validation thresholds. [Frozen protocol manifest](outputs/congelamento/manifesto_teste_oficial_v1.json)

## Official test results

Average precision (AP) measures how well the scores rank the images. Recall is the proportion of defects detected. The false alarm rate uses defect-free images as its denominator. The results come from the [saved official report](outputs/teste_oficial/avaliacao.json).

| Model | AP | Recall | False alarms | TP / FP / TN / FN | CPU p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Texture baseline | 0.1587 | 8/110 (7.27%) | 30/894 (3.36%) | 8 / 30 / 864 / 102 | 4.52 / 5.88 |
| Full-image CNN 96 × 256 | 0.8142 | 81/110 (73.64%) | 45/894 (5.03%) | 81 / 45 / 849 / 29 | 1.68 / 2.77 |
| Full-image CNN 160 × 448 | 0.8241 | 84/110 (76.36%) | 28/894 (3.13%) | 84 / 28 / 866 / 26 | 2.16 / 3.46 |
| MobileNetV3Small | 0.8271 | 86/110 (78.18%) | 52/894 (5.82%) | 86 / 52 / 842 / 24 | 10.24 / 17.72 |
| Strip-based CNN | 0.8178 | 82/110 (74.55%) | 29/894 (3.24%) | 82 / 29 / 865 / 28 | 4.11 / 6.72 |

Neural network scores were computed in batches of 16 images. CPU latency was measured one image at a time, after 20 warm-up images per model, from the decoded image to the score, including preprocessing.

MobileNetV3Small had the highest AP and detected two more defects than the reference, with 24 additional false alarms. The 96 × 256 px CNN had the lowest median latency. The reference had the lowest false alarm rate.

## Recall by area and error analysis

The area cutoffs came from positive images in the fitting split and use the number of annotated pixels in the original mask. The table shows detected defects out of all defects in each band.

| Model | Up to 1,187 px | 1,188 to 3,671 px | Above 3,671 px |
|---|---:|---:|---:|
| Texture baseline | 1/27 | 4/42 | 3/41 |
| Full-image CNN 96 × 256 | 16/27 | 29/42 | 36/41 |
| Full-image CNN 160 × 448 | 17/27 | 31/42 | 36/41 |
| MobileNetV3Small | 15/27 | 33/42 | 38/41 |
| Strip-based CNN | 18/27 | 29/42 | 35/41 |

The strip-based CNN detected one more defect than the reference among the 27 smallest defects and three fewer across the other two bands combined. Twelve defects went undetected by all five models. Notebook 03 shows official masks and crops for the selected false negatives, along with the original images for the false alarms. The comparison is descriptive, and the image-level split leaves independence by physical part or batch undetermined.

## Notebook workflow

The three notebook pairs present the same analysis in Portuguese and English and share the implementation in `src/kolektorsdd2/`. The final notebook uses the scores and alerts saved during the official evaluation.

| Stage | PT-BR | EN-US | Evidence |
|---|---|---|---|
| 01 - Data and protocol | [PT-BR](notebooks/pt_br/01_dados_e_protocolo.ipynb) | [EN-US](notebooks/en_us/01_dados_e_protocolo.ipynb) | Dataset integrity, pilot run, and development split. |
| 02 - Models and validation | [PT-BR](notebooks/pt_br/02_modelos_e_validacao.ipynb) | [EN-US](notebooks/en_us/02_modelos_e_validacao.ipynb) | Comparison of the five models and alert checks by image ID during the evaluation rehearsal. |
| 03 - Official test and error analysis | [PT-BR](notebooks/pt_br/03_teste_e_analise_de_erros.ipynb) | [EN-US](notebooks/en_us/03_teste_e_analise_de_erros.ipynb) | Test metrics, latency, recall by area, and analysis of selected errors. |

## Running locally

This portfolio copy includes the saved tables. Figures derived from dataset images are available in the local version. End-to-end execution requires the local data and experiment artifacts. The manifest records the original hashes for traceability.

## Data and attribution

The images and annotations in the Kolektor Surface-Defect Dataset 2 were provided by Kolektor Group d.o.o. and distributed by ViCoS Lab under CC BY-NC-SA 4.0. The visual inspection uses crops, enlargements, and overlays derived from the official annotations. [Dataset page](https://www2.vicos.si/resources/kolektorsdd2/) · [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/)
