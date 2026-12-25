# Datasets

No email is stored in this repository. Git ignores everything in this folder except this file.

```bash
phishstudy download
```

This downloads both archives, checks that they are the versions used in the study, and extracts only the files the experiments read.

If a download fails, get the archives in a browser and run:

```bash
phishstudy download --greco-zip archive.zip --gutierrez-zip cross-model-phishing.zip
```

| | Greco et al. | Gutierrez et al. |
| :--- | :--- | :--- |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) | [Zenodo, 10.5281/zenodo.20250116](https://doi.org/10.5281/zenodo.20250116) |
| **Used in** | Experiment A | Experiment B |
| **Contents** | 1,000 emails for each mix of human or machine, legitimate or phishing | 5,000 human and 4,986 generated phishing emails with 17 style features |
| **After cleaning** | 3,168 | 9,570 |
| **Licence** | See the Kaggle page | Data CC BY 4.0, code MIT |

SHA-256:

```text
Greco      fec7d291249d8f5701303bea690c79f0dd28e2d65bb524d1ad08ff91abea347d
Gutierrez  8366769dd18e8c10a78dc5f30389caa70491116deeda8dd5ec27a361717c2d2d
```

The archives contain real and generated phishing messages. Do not open links in them, and do not commit them.
