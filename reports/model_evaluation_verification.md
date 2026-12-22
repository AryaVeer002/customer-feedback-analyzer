# Model Evaluation Verification

## Reproduction

Saved artifacts were reloaded and evaluated against partitions recreated with seed 42. Results reproduced the existing report exactly.

| Task/model | Original accuracy / macro F1 | Reproduced accuracy / macro F1 | Method |
|---|---:|---:|---|
| Sentiment | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 20% group-held-out text |
| Complaint | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 20% group-held-out text |
| Priority combined logistic regression | 0.4818 / 0.4579 | 0.4818 / 0.4579 | Stratified 20% row split |
| Priority ANN | 0.4895 / 0.4648 | Existing saved-run report | Same outer priority split |
| Priority combined, group-held-out | 0.4907 accuracy | Existing saved-run report | 20% group-held-out text |

## Partition checks

The sentiment partition contains 24,259 train and 5,741 test rows; complaint has the same row totals. Both have **0 shared `feedback_text` values**. Sentiment test distribution is Negative 2,544, Positive 1,855, Neutral 1,342. Complaint test distribution contains all eight classes, from Pricing 381 to Product Quality 1,133. Priority's stratified test distribution is Low 2,040, High 1,980, Medium 1,980.

## Why 100% is possible here

It is not caused by exact-text train/test overlap: the group check is zero. The dataset has only 2,154 unique texts and appears template-generated, with strongly class-specific vocabulary and constructions. Unseen messages remain very close variants of training templates. Perfect accuracy is therefore a property of this restricted dataset, not evidence that the models will generalize equally well to natural, novel customer language.

## Methodology and comparison

Sentiment/complaint compare Multinomial NB, Linear SVM, and a group-aware GridSearchCV logistic-regression candidate. Ties are resolved by insertion order, selecting NB; all three reached 1.0 on this test data. Priority compares text-only (0.4775), structured-only (0.3663), and combined (0.4818). Structured fields add a small 0.43-point gain over text-only but are weak alone. The ANN uses the same priority outer train/test split and comparable inputs: TF-IDF reduced to 100 SVD dimensions plus structured features. Its 0.4895 accuracy is a modest 0.77-point gain over combined logistic regression.

## Limitations and conclusion

There are 2,093 unique messages with conflicting priority labels. Consequently, priority cannot be deterministically inferred from wording alone. The priority row split is appropriate for testing context fields but may be optimistic due to repeated text; the separate group-held-out result is the relevant unseen-wording estimate. No feature or target leakage was found, but the result should be presented as dataset-bound rather than production-ready.

