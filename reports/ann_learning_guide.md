# ANN Learning Guide

## Why this ANN exists

Priority is the only task that benefits from both language and customer context, so it is the project’s ANN task. It is a benchmark, not the deployed app model: the saved combined logistic-regression pipeline is simpler and has directly available probabilities.

```mermaid
flowchart LR
  T[TF-IDF, max 3000] --> S[SVD: 100 components]
  C[Channel, customer type, value, tenure] --> E[One-hot + scale]
  S --> X[Concatenate]
  E --> X
  X --> H1[Dense 96 ReLU + Dropout 0.25]
  H1 --> H2[Dense 48 ReLU + Dropout 0.15]
  H2 --> O[Dense 3 Softmax]
```

## Actual implementation

`train_ann` fits TF-IDF on priority training text only, reduces it with `TruncatedSVD(n_components=100)`, and horizontally concatenates it with the encoded/scaled structured vector. SVD makes the sparse text space dense and practical for Keras. The input width is the 100 SVD components plus the structured output width.

Each dense neuron computes `z = w·x + b`. ReLU returns `max(0,z)`, allowing non-linear combinations. Dropout randomly hides a fraction of training activations to discourage over-reliance on particular units. Softmax converts the final three logits into class probabilities that sum to one.

The labels are integer-encoded High, Low, and Medium. Sparse categorical cross-entropy penalizes the probability assigned away from the true class. Adam is the optimizer; during backpropagation it uses the loss gradient to update weights. The model trains for at most 30 epochs, in batches of 128, with 15% of the training partition reserved for validation. Early stopping watches validation loss, waits four non-improving epochs, and restores the best weights. The recorded run stopped after 10 epochs.

## Result and interpretation

The ANN achieved 0.4895 accuracy and 0.4648 macro F1 on the same outer priority test split used by the traditional comparison. The combined logistic-regression baseline achieved 0.4818 / 0.4579. The ANN gain is small, consistent with noisy/conflicting labels rather than strong latent signal. Do not infer that a neural network is “better” in a practical sense from this small difference; it is more complex, slower to retrain, and not wired into UI inference.

## Caveat

The outer test partition is protected. However, the ANN validation fraction is a random split within training and may share duplicate feedback text with its training portion. A future experiment should supply a group-aware internal validation partition while retaining the same outer test set.

