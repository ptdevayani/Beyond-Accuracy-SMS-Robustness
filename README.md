# Beyond Accuracy
### Evaluating SMS spam classifier robustness under controlled text modifications

How robust are SMS spam classifiers when spelling and formatting change?

Beyond Accuracy compares word-level and character-level TF-IDF with logistic regression to investigate how different text representations respond to controlled text modifications. The study evaluates classification performance and robustness rather than claiming reliable real-world spam detection.

## Dataset and methodology

- UCI SMS Spam Collection: 5,574 raw rows; 5,159 after cleaning (4,517 ham, 642 spam).
- Remove invalid records, conflicting normalized keys and duplicate keys before splitting; normalize keys by lowercasing and collapsing whitespace.
- Five stratified 75/25 train/test splits (seeds 42, 21, 100, 7, 123); 3,869 training and 1,290 test messages per split. Fit each pipeline on training data only.
- Word TF-IDF with default tokenizer vs character TF-IDF (3–5 character n-grams); both use logistic regression, `class_weight="balanced"`, `max_iter=1000`.
- Evaluate the same held-out messages in three conditions: original text; swap second and third letters of alphabetic words of at least five letters; insert spaces between letters of eight selected words (`free`, `win`, `cash`, `prize`, `claim`, `call`, `urgent`, `offer`). Apply transformations to both classes. No test-time retraining.
- Report spam precision, recall, F1, accuracy and changed-spam recall. An always-ham baseline scores approximately 87.5% accuracy.

## Results

The following results are from experiments conducted in Google Colab, summarized over five splits. SD is sample standard deviation, not a confidence interval. All other table metrics are means.

| Condition | Representation | Accuracy | Precision | Recall | F1 (mean ± SD) |
|---|---|---:|---:|---:|---:|
| Clean | Word TF-IDF | 0.9783 | 0.9033 | 0.9255 | 0.9142 ± 0.0176 |
| Clean | Character TF-IDF | 0.9871 | 0.9762 | 0.9193 | 0.9468 ± 0.0147 |
| Typos | Word TF-IDF | 0.9645 | 0.8253 | 0.9081 | 0.8646 ± 0.0168 |
| Typos | Character TF-IDF | 0.9823 | 0.9779 | 0.8783 | 0.9254 ± 0.0096 |
| Spaced words | Word TF-IDF | 0.9809 | 0.9441 | 0.9006 | 0.9217 ± 0.0144 |
| Spaced words | Character TF-IDF | 0.9850 | 0.9849 | 0.8932 | 0.9367 ± 0.0143 |

![Mean F1 across five splits, with standard deviation error bars](results/repeated_robustness.png)

### Observations

- Character TF-IDF has higher F1 in 14 of 15 paired split-condition comparisons; the exception is spaced words at seed 7.
- Under typos, mean F1 drops by approximately 0.050 for word TF-IDF and 0.021 for character TF-IDF. The character model has higher mean precision but lower spam recall in all five typo splits at the configured thresholds.
- Under spacing, word-model mean F1 rises slightly. Only 169–181 of 1,290 messages were changed per split; 112–116 of the 161 spam messages were changed. Changed-spam mean recall was 0.9424 (word) and 0.9476 (character). This does not establish improvement on affected messages because the clean recall for that same subset was not separately measured.

## Reproduce

1. Open `Beyond_Accuracy.ipynb` in Google Colab or Jupyter with Python 3.
2. Install dependencies if needed (`pip install -r requirements.txt` in a terminal).
3. Run all cells. The notebook attempts to download the official UCI archive; alternatively download and extract `SMSSpamCollection` from the dataset page and place it beside the notebook.
4. The notebook writes CSV results and PNG figures into the working directory. Compare against the supplied `results/` artifacts. Library versions from the original execution were not recorded, so exact numerical reproducibility across environments is not guaranteed.

## Limitations

Single historical dataset, overlapping splits, possible near-duplicate/template leakage, synthetic edits assumed to preserve labels, unequal perturbation coverage, fixed thresholds, and no external evaluation or statistical significance testing. The observations suggest robustness differences for the specific experiment rather than universal model superiority. Estimated probabilities are not calibrated confidence. No real-world deployment or human study was performed.

## Files

- `Beyond_Accuracy.ipynb`: consolidated notebook for reproducing the experiments.
- `results/repeated_experiment_results.csv`: 30 experimental rows across five splits, two representations and three conditions.
- `results/experiment_summary.csv`: mean and standard deviation.
- `results/repeated_robustness.png`: mean F1 comparison with standard deviation error bars.
- `requirements.txt`: unpinned runtime dependencies.

## Dataset attribution

Dataset: Almeida and Hidalgo (2012), [SMS Spam Collection, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), DOI: 10.24432/C5CC84. Consult the dataset source for license and attribution. The raw dataset is not redistributed in this repository.

## Acknowledgment

AI tools were used to support the implementation, analysis and documentation of this project.
