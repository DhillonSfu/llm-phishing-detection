# Do Phishing Detectors Generalize Across LLMs?

**Authorship shortcuts and generator shift in phishing detection**

[![CI](https://github.com/DhillonSfu/llm-phishing-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/DhillonSfu/llm-phishing-detection/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-12554d)
![scikit-learn 1.8](https://img.shields.io/badge/scikit--learn-1.8-12554d)

A phishing filter can score well by learning **who wrote** an email instead of **whether it is phishing**. We trained the same model on different mixes of human and AI-written email to measure how much that matters.

![Error rates for confounded and balanced training](docs/figures/shortcut.png)

**[Explore the results interactively](https://dhillonsfu.github.io/llm-phishing-detection/)** · [Methods](docs/methodology.md) · [Reproducibility](docs/reproducibility.md) · [Limitations](docs/limitations.md)

## Key findings

1. **The training mix decided whether the filter worked.** With human-written legitimate email and AI-written phishing, logistic regression flagged **99.5%** of legitimate AI-written email. With a balanced mix of the same size, it flagged **6.5%**.
2. **The failure runs both ways.** The first model also missed **66.3%** of human-written phishing. The balanced model missed 5.6%.
3. **A new generator mostly breaks the threshold.** When the target LLM was left out of training, authorship F1 fell from **0.953 to 0.835**, but AUROC only fell from 0.977 to 0.953.
4. **A few labels help, at a cost.** Resetting the threshold with 25 labelled emails per class raised F1 from 0.835 to **0.903**. False alarms rose from 6.9% to 11.5%.

This was a course research project. It has not been peer reviewed.

## Two separate questions

| | Experiment A | Experiment B |
| :--- | :--- | :--- |
| **Question** | Does a classifier learn phishing or authorship? | Does an authorship classifier work on an LLM it never saw? |
| **Predicts** | Phishing or legitimate | Human or machine (every email is phishing) |
| **Data** | Greco et al., 3,168 emails after cleaning | Gutierrez et al., 9,570 emails after cleaning |
| **Input** | TF-IDF of words and word pairs | 17 published style features |
| **Models** | Logistic regression, multinomial naive Bayes | Logistic regression, Gaussian naive Bayes |
| **Testing** | 4 folds that keep near-copies together, 10 seeds | 5 random splits, one fixed test set per generator |

We planned to test phishing detection on an unseen LLM directly. No public dataset we found labels both legitimate and phishing email by generator, so each experiment answers half of that question.

![Which emails each condition trains on](docs/figures/design.png)

## Experiment A: the authorship shortcut

Every model trains on 716 emails, half of them phishing. Only the authorship mix changes.

| Training mix | F1 on machine email | F1 on human email |
| :--- | ---: | ---: |
| Human only | 0.609 | **0.929** |
| Machine only | **0.976** | 0.571 |
| Confounded (human legitimate, machine phishing) | 0.667 | 0.500 |
| **Balanced** | **0.929** | **0.923** |

*Logistic regression, mean of four folds.*

The confounded model caught 99.3% of AI-written phishing. That looks excellent, but it flagged almost every AI-written email. Its AUROC on machine email was only 0.600, so no threshold would fix it.

![Error rates for every training mix and both models](docs/figures/training-mix.png)

**How stable is it?** Across ten seeds, the confounded false-positive rate was 0.995 ± 0.001 and the balanced one 0.053 ± 0.009 (mean ± standard deviation).

## Experiment B: an unseen generator

![F1 and AUROC for every training source and target generator](docs/figures/transfer.png)

F1 depends on where the cut-off sits. AUROC only asks whether machine emails score higher than human ones. A falling F1 with a steady AUROC means the ranking survives and the cut-off is in the wrong place.

Llama 3.3 was the hardest target. A model trained on GPT-4.1 caught only half of Llama's emails. Llama's phishing uses fewer calls to action and less time pressure, so by these features it reads more like a person's.

![Style differences between generators](docs/figures/feature-shift.png)

### Resetting the threshold

| Labelled emails per class | 0 | 25 | 50 | 100 | 200 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Trained on one other generator | 0.835 | 0.903 | 0.910 | 0.916 | 0.916 |
| Trained on both others, pooled | 0.845 | 0.904 | 0.912 | 0.918 | 0.916 |

*Mean F1 for logistic regression. With the target in training, F1 is 0.953.*

![F1 and false alarms as labelled emails are added](docs/figures/recalibration.png)

## Run it

You need Python 3.12. The full study takes about five minutes on a laptop.

```bash
git clone https://github.com/DhillonSfu/llm-phishing-detection.git
cd llm-phishing-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

phishstudy download              # fetches both datasets and checks their SHA-256
phishstudy run-a
phishstudy run-b
phishstudy verify                # compares 144 values with the report
phishstudy figures
```

`verify` and `figures` also work without the datasets, using the results in this repository. If a download fails, see [data/README.md](data/README.md).

```bash
pytest                           # synthetic data only
```

The [Reproduce](.github/workflows/reproduce.yml) workflow runs the whole study on GitHub's servers from the public datasets.

## Repository

```text
src/phishstudy/   Data checks, both experiments, metrics, figures and command line
tests/            Tests on invented data and on the published results
results/          Aggregate results and the values printed in the report
docs/             Methods, reproducibility, limitations, figures and results page
data/             How to get the datasets. No email is stored here
```

## Limitations

- The machine-written emails in Experiment A come from ChatGPT and WormGPT and were collected differently from the human ones, so some of what separates them may be formatting.
- Experiment B uses one prompt template per generator and contains no legitimate email.
- The test sets are roughly balanced. Precision would be lower at real phishing rates.
- The models are deliberately simple. Pretrained transformers may handle shift better.

[More on limitations](docs/limitations.md)

## Responsible use

This project only evaluates classifiers. It does not generate phishing, test ways around filters or publish email text. The interactive page shows aggregate results and accepts no email.

## Credits

**Research:** Parmvir Singh Dhillon and Ahmed Mohamad, CMPT 419, Simon Fraser University, Fall 2026. Instructor: Ke Wang. We contributed equally (50% each) and worked together on the research design, methods, analysis, report and presentation.

**This repository:** After the course I, Parmvir, rebuilt the code from our report with AI coding assistance. I added the tests, confidence intervals, near-copy check, figures and results page. The original scripts are not included.

**Data and prior work:** Experiment B uses the features and builds on the threshold-reset idea of Gutierrez et al.

- F. Greco, G. Desolda, A. Esposito and A. Carelli. [David versus Goliath: Can Machine Learning Detect LLM-Generated Text?](https://ceur-ws.org/Vol-3731/paper41.pdf) ITASEC 2024. [Dataset](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails).
- R. Gutierrez, W. Villegas-Ch and J. Govea. Cross-model evaluation of phishing detectors against LLM-generated emails, 2026. [Dataset and code](https://doi.org/10.5281/zenodo.20250116), CC BY 4.0 and MIT.
- R. Geirhos et al. [Shortcut learning in deep neural networks](https://doi.org/10.1038/s42256-020-00257-z). Nature Machine Intelligence, 2020.

No open-source licence is granted. The research belongs to both authors, and the datasets keep their own terms.
