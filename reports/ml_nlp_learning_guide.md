# ML and NLP Learning Guide

## Start with the actual data

A Pandas `DataFrame` is a labelled table. Here `pd.read_csv` produces 30,000 rows and nine columns. `isna().sum()` checks missing values, `duplicated()` checks complete repeats, and `nunique()` revealed only 2,154 unique messages. That observation matters more than chasing a high score: repeated templates can make a classifier look unusually strong. NumPy supplies efficient numeric arrays when the ANN concatenates text and customer features. Seaborn/Matplotlib make the label counts and outlier boxplots in `reports/figures`.

Feature engineering means turning raw columns into model inputs. `feedback_id` is excluded because it is an arbitrary identifier. `channel` and `customer_type` are categorical, so one-hot encoding creates columns such as `channel_Email`. Order value and tenure are numeric and receive `StandardScaler` in the structured pipelines. Scaling prevents one large-valued feature from dominating a regularized linear model.

## Supervised classification

Supervised learning maps known inputs to known labels. This project has three classification targets: sentiment (three classes), complaint type (eight classes), and priority (three classes). Training learns on a train partition; testing estimates performance on withheld examples. A random seed makes a split reproducible.

For sentiment and complaint, `GroupShuffleSplit` groups by `feedback_text`. This is stricter than a normal random split: every occurrence of a message is entirely train or entirely test. `GridSearchCV` evaluates logistic-regression `C` values and n-gram alternatives across group-aware folds, selecting by macro F1. NB, SVM, and tuned logistic regression are then compared.

## Text to TF-IDF

The cleaner lowercases and compresses whitespace. It does not remove stopwords: words such as “not” can change a complaint's meaning. Tokenization is performed by `TfidfVectorizer`'s default token pattern. A vocabulary is the set of learned tokens; this project uses word unigrams and bigrams, so “late” and “late delivery” can each be features.

Bag of Words counts token occurrences. TF-IDF improves this by downweighting terms that occur in many documents and upweighting words distinctive to one document. In outline form, `tfidf(t,d) = term_frequency(t,d) × inverse_document_frequency(t)`. The result is a sparse matrix: most messages do not contain most vocabulary words, so zeros are stored efficiently.

## Models actually used

- Multinomial Naive Bayes estimates class likelihoods from non-negative TF-IDF features and assumes conditional independence. It is fast and was selected for the perfect text-task tie.
- Linear SVM finds separating hyperplanes with margins; it was evaluated but not saved as the selected model.
- Logistic regression learns class probabilities. It is used for all priority variants and supports confidence display.
- The ANN is a separate priority comparison, explained in the ANN guide.

## Evaluation vocabulary

Accuracy is correct predictions divided by all predictions. Precision asks, “when the model predicts a class, how often is it right?” Recall asks, “of real examples of that class, how many were found?” F1 is their harmonic mean. A confusion matrix puts actual classes in rows and predicted classes in columns. A classification report gives those measures for each class.

Macro averages give every class equal weight, useful when a minority class such as Packaging must matter. Weighted averages weight each class by support, so large classes influence the score more. The report stores both. The priority task has balanced-ish classes but remains weak because labels conflict for the same text; its 48-49% accuracy must not be represented as high-quality business automation.

## Practical code trail

Read `src/preprocessing.py` first, then `src/feature_engineering.py`, then `train_text_task` and `priority_experiments` in `src/train_models.py`. Finally inspect `src/evaluation.py` to connect predictions to metrics. A useful exercise is changing only `ngram_range`, rerunning training, and comparing the generated report without changing the evaluation split.

