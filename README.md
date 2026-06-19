This project is a comprehensive implementation of **Byte Pair Encoding (BPE)** tokenization, followed by the development of a **Skip-Gram Word2Vec** model to generate semantic embeddings from code and docstrings.

---

## Project Overview

The project follows a standard Natural Language Processing (NLP) pipeline tailored for programming data:

1. **Dataset Analysis:** Loads and inspects a large-scale Python functions dataset (`python_functions_and_documentation_dataset.csv`), managing ~455k samples and partition splits (train/valid/test).
2. **BPE Tokenizer:** A custom implementation of Byte Pair Encoding from scratch. It handles whitespace-aware tokenization and includes:
* Training separate tokenizers for code, docstrings, and a combined corpus.
* Encoding/decoding functionality with vocabulary mapping.


3. **Word2Vec Embedding:** Implements a Skip-Gram model with negative sampling to learn vector representations of tokens.
4. **Evaluation:** Includes metrics for tokenizer quality (OOV rate, consistency, compression ratio) and embedding visualization using t-SNE.

---

## 🛠 Prerequisites

Ensure the following libraries are installed:

```bash
pip install pandas numpy matplotlib scikit-learn tqdm torch tensorflow

```

---

## Key Components

* **`BPETokenizer`**: A custom class that trains vocabulary based on merge frequencies, handles unknown tokens (`<unk>`), and maps symbols to IDs.
* **`SkipGram`**: A neural network model (using NumPy) that trains on token pairs within a defined window size to capture semantic context.
* **Evaluation Suite**: Provides Jaccard similarity, boundary precision/recall/F1 metrics, and OOV rates to evaluate how well BPE segments professional code tokens.

---

## How to Run

1. **Load Data:** Ensure the dataset is accessible in `/kaggle/input/python-functions-with-docstrings/`.
2. **Train Tokenizers:** Run the BPE training cells to generate the tokenizers. They will be saved to `/kaggle/working/bpe_models/`.
3. **Train Embeddings:** Execute the `SkipGram` training loop. The script automatically handles batching, negative sampling, and normalization.
4. **Evaluate & Visualize:** Use the final cells to compute evaluation metrics and generate a t-SNE plot to visualize token clusters.

---

## Evaluation Summary

The tokenizer's performance can be assessed through the metrics generated in the final evaluation report:

* **Compression Ratio:** Measures how efficiently the BPE model reduces the token count.
* **Boundary Precision/Recall/F1:** Evaluates how well the model segments words compared to reference tokens.
* **Consistency:** Verifies if the tokenizer is deterministic for specific tokens.

---
