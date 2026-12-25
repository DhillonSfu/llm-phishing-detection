# Methodology

## Cleaning

Both datasets go through the same steps: decode HTML, lowercase, then remove links, email addresses, HTML tags, text in square brackets and standalone numbers.

| Emails left | Human legitimate | Human phishing | Machine legitimate | Machine phishing |
| :--- | ---: | ---: | ---: | ---: |
| Greco (from 1,000 each) | 700 | 478 | 990 | 1,000 |

| Emails left | Human | GPT-4.1 | DeepSeek 3.2 | Llama 3.3 70B |
| :--- | ---: | ---: | ---: | ---: |
| Gutierrez (all phishing) | 4,584 | 1,665 | 1,665 | 1,656 |

- **Greco:** intent comes from the file an email is in, because the machine-written legitimate file is labelled 1. Repeated texts are kept once. Texts with conflicting labels are removed.
- **Gutierrez:** every copy of a repeated text is removed.

## Experiment A: phishing or legitimate

1. Emails with at least 0.85 cosine similarity on 4-character sequences are linked into groups.
2. Four stratified folds keep each group together, so near-copies never cross from training to test.
3. Each condition samples 716 training emails from the other three folds: 358 from each of two groups, or 179 from each of four.
4. TF-IDF (single words and pairs, up to 20,000 terms) is fitted on those emails only.
5. Every model is tested on human and machine emails separately.

The main table uses seed 42. The stability check repeats everything with seeds 42 to 51.

**Intervals.** The 95% intervals resample the groups of near-copies 2,000 times. They reflect which emails were tested, not which were used for training. An interval of exactly 0% or 100% only means that no opposite case was seen.

## Experiment B: human or machine

1. Hold out 25% of human emails (balanced by source) and of each generator's emails (balanced by theme).
2. For each target generator, use one test set: its held-out emails and the same number of human ones.
3. Train on 1,242 human and 1,242 generated emails. The generated ones come from the target, one other generator, or both others (621 each).
4. Fill missing values with the median and standardize, using training data only.
5. Repeat for seeds 42 to 46 and average.

**Resetting the threshold.** Draw 25 to 200 labelled emails per class from data that was held back from both training and testing. Choose the threshold with the best F1 on them, then score the unchanged test set.

## Models and metrics

Logistic regression uses C = 1 and up to 1,000 iterations. Multinomial naive Bayes uses alpha = 1. Gaussian naive Bayes uses its defaults. Nothing is tuned on test data.

| Metric | Meaning |
| :--- | :--- |
| Recall | Share of positives caught |
| False-positive rate | Share of negatives wrongly flagged |
| F1 | Balance of precision and recall at the chosen threshold |
| AUROC | Chance that a random positive scores above a random negative. No threshold involved |

The positive class is phishing in Experiment A and machine-written in Experiment B.

## Style differences

For each feature, the difference between a generator's mean and the human mean is divided by the standard deviation of the whole cleaned corpus.
