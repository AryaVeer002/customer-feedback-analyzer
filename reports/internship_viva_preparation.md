# Internship Viva Preparation

## Project and data

1. **What does the project do?** It predicts sentiment, complaint type, and priority from customer feedback.
2. **What is the dataset size?** 30,000 rows and nine columns.
3. **Why exclude `feedback_id`?** It is an identifier, not a causal customer signal.
4. **What are the three targets?** Sentiment, complaint type, and priority.
5. **How many complaint classes exist?** Eight.
6. **What customer context is used for priority?** Channel, customer type, order value, and days as customer.
7. **Were missing values present?** No; validation checks the schema and text anyway.
8. **Why keep repeated text?** It is part of the supplied distribution and can reflect repeated real support issues.
9. **How many unique texts exist?** 2,154.
10. **What is the key data-quality concern?** 2,093 texts have conflicting priority labels.

## Pandas and EDA

11. **Why use Pandas?** It loads, validates, groups, and summarizes tabular data.
12. **How were duplicates inspected?** With `duplicated`, ID uniqueness, and `nunique` on text.
13. **Why inspect skew and outliers?** Order value and tenure are right-skewed; it informs scaling and interpretation.
14. **Were outliers deleted?** No; removing them would change the original data without a business rule.
15. **What does a count plot show?** The support per label or category.
16. **What does a boxplot show?** Median, spread, and potentially extreme numeric observations.
17. **What is a DataFrame?** A labelled two-dimensional data table.
18. **Why use a fixed seed?** It makes split and training outcomes reproducible.

## NLP and features

19. **What preprocessing is used?** Lowercasing and whitespace normalization.
20. **Why not aggressively remove stopwords?** Negation and short support words can affect meaning.
21. **What is tokenization?** Splitting text into model-readable terms; the vectorizer performs it.
22. **What is a vocabulary?** The learned set of text features.
23. **What is Bag of Words?** A representation based on word occurrence counts.
24. **What is TF-IDF?** A weighting that emphasizes terms distinctive to a document.
25. **Why TF-IDF over raw counts?** Frequent generic words receive less influence.
26. **What are n-grams here?** Unigrams and two-word phrases such as “late delivery.”
27. **What is a sparse matrix?** A compact representation that stores mostly nonzero text-feature entries.
28. **How are categories encoded?** `OneHotEncoder(handle_unknown='ignore')`.
29. **Why scale numeric inputs?** To put value and tenure on comparable ranges for linear learning.
30. **What happens for an unseen channel?** The encoder safely ignores that category rather than crashing.

## Training and models

31. **What is supervised learning?** Learning from inputs paired with known labels.
32. **What is classification?** Predicting one label from a finite set.
33. **Which text models were compared?** Multinomial NB, Linear SVM, and logistic regression.
34. **Which model was saved for sentiment/complaint?** Multinomial Naive Bayes after a tied comparison.
35. **What does Naive Bayes assume?** Conditional independence of features given the class.
36. **Why test logistic regression?** It is a strong interpretable baseline with probabilities.
37. **Why test a Linear SVM?** It is effective for high-dimensional sparse text.
38. **What is hyperparameter tuning?** Selecting model settings from evidence rather than guessing.
39. **What was tuned?** Logistic-regression `C` and TF-IDF n-gram range.
40. **What is GridSearchCV?** A systematic cross-validated parameter search.

## Splitting and leakage

41. **What is a train/test split?** Train fits parameters; test is withheld for final evaluation.
42. **Why group by feedback text?** To keep exact duplicate messages out of both partitions.
43. **Was there overlap for sentiment/complaint?** No, independently verified zero shared text values.
44. **Why is random splitting risky here?** A model could memorize template wording and be tested on it.
45. **Is TF-IDF leakage-free?** Yes; each vectorizer is fit on its training data only.
46. **What is target leakage?** Supplying information that directly reveals the target; no target column enters features.
47. **Is priority evaluated differently?** Yes, with a stratified row split plus a group-held-out check.
48. **Why have both priority evaluations?** Context comparison needs row-level variation; unseen wording needs group isolation.
49. **What is the priority split caveat?** Repeated wording may cross its primary train/test split.
50. **How would you strengthen ANN validation?** Use group-aware internal validation too.

## Metrics

51. **What is accuracy?** Correct predictions divided by all predictions.
52. **What is precision?** Correct predicted instances divided by predicted instances of a class.
53. **What is recall?** Correct predicted instances divided by actual instances of a class.
54. **What is F1?** Harmonic mean of precision and recall.
55. **Why macro F1?** It weights every class equally.
56. **Why weighted F1?** It reflects class support proportions.
57. **What is a confusion matrix?** Actual-versus-predicted count table.
58. **Why are sentiment and complaint 100%?** Template-like, highly separable dataset language; not duplicate test leakage.
59. **What is priority combined accuracy?** 48.18% in the saved reproducible run.
60. **What is the priority ANN result?** 48.95% accuracy and 46.48% macro F1.

## ANN, app, and defence questions

61. **Why use an ANN?** To compare a nonlinear feed-forward model on text-plus-context priority features.
62. **What is ANN input?** 100 SVD text components concatenated with structured features.
63. **What are its hidden layers?** Dense 96 ReLU then Dense 48 ReLU, with dropout.
64. **Why softmax output?** It produces probabilities over three mutually exclusive classes.
65. **What loss is used?** Sparse categorical cross-entropy.
66. **What optimizer is used?** Adam.
67. **What is early stopping?** Stop after validation loss fails to improve for four epochs and restore best weights.
68. **Why is ANN not used by the app?** The selected logistic pipeline is simpler and is the trained deployment artifact.
69. **How are models saved?** Joblib for scikit-learn pipelines and `.keras` for the ANN.
70. **Does inference retrain?** No; it only loads saved artifacts.
71. **How does the app handle empty text?** It catches a validation error and displays it.
72. **What does confidence mean?** Maximum predicted class probability, not guaranteed correctness or urgency.
73. **What are the main limitations?** Template-specific perfect scores and conflicting priority labels.
74. **What would you improve first?** Obtain consistent priority annotation guidelines and more natural, independent feedback.
75. **How would you deploy safely?** Monitor drift, log human overrides, calibrate thresholds, and retain human review for priority.

