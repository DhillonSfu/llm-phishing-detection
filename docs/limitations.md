# Limitations

## What the study cannot say

- **It is not a test of phishing detection on an unseen LLM.** Experiment A mixes two generators without labels. Experiment B has no legitimate email. Their scores cannot be combined.
- **It does not show how common the shortcut is.** Experiment A builds an extreme case on purpose to measure how large the effect can be.
- **It does not estimate real-world precision.** The test sets are roughly balanced, while real inboxes contain far less phishing.

## Data

- Human and machine emails in the Greco data were collected and formatted differently. Part of the gap may come from that rather than from writing style.
- Many machine emails share prompt families. Removing near-copies does not remove shared prompts.
- The Gutierrez emails use one prompt template per generator.
- The datasets were published in 2024 and 2026. Newer models may write differently.

## Statistics

- The five splits in Experiment B reuse the same emails, so they are not independent. Their spread is not a confidence interval.
- One balanced result is less certain than it looks. In the main run, 7.1% of human legitimate emails were flagged, with a 95% interval of 2% to 16%, because one large group of similar emails has a strong effect. Across ten seeds the mean is 3.9%.
- Resetting the threshold needs labelled emails from the new generator and raises false alarms. For Llama with 100 labels per class, recall rose from 52% to 94%, while false alarms rose from 5.5% to 19.1%.

## What would answer the original question

A dataset with matched legitimate and phishing emails for each named generator, documented prompts, and both generators and prompt families held out for testing.
