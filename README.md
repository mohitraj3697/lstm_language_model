# Word Predictor - LSTM Architecture & Technical Documentation

This repository contains a deep learning model for next-word prediction built using PyTorch and trained on GPU hardware. Below are the complete architectural specifications, dataset characteristics, training hyperparameters, performance metrics, and deployment details.

---

## Technical Overview

- Framework: PyTorch (training and deployment) / TensorFlow Keras (alternative script)
- Hardware Acceleration: NVIDIA GeForce RTX 4050 Laptop GPU (CUDA)
- Deployment Interface: Streamlit Web Application
- Saved Artifacts: `model.pkl`, `tokenizer.pkl`, `config.json`

---

## Performance Metrics

Evaluation on the full dataset of 26,383 n-gram sequences yielded the following results:

- Accuracy: 90.54%
- Loss: 0.5345 (Cross-Entropy Loss)
- Total Trained Sequences: 26,383
- Vocabulary Coverage: 4,994 unique tokens

---

## Model Architecture

The model uses a stacked two-layer Long Short-Term Memory (LSTM) network designed to capture sequential text context and output class probabilities across the vocabulary.

### Layer Specifications

1. Embedding Layer
   - Vocabulary Size: 4,994 (4,993 unique words + 1 zero-padding index)
   - Embedding Dimension: 100
   - Padding Index: 0

2. LSTM Layer 1 & Layer 2 (Stacked LSTM)
   - Input Dimension: 100
   - Hidden Unit Dimension: 150 units per layer
   - Stacked Layers: 2
   - Batch Format: `batch_first=True`
   - Sequence Context Selection: Extracted final hidden state from the last sequence step `lstm_out[:, -1, :]`

3. Dense Fully Connected Layer (Output Layer)
   - Input Dimension: 150
   - Output Dimension: 4,994 (logits corresponding to each word in the vocabulary)
   - Loss Criteria Activation: Implicit Softmax via PyTorch `CrossEntropyLoss`

---

## Dataset & Preprocessing Pipeline

1. Dataset Source: `dataset.txt` / `next_word_predictor.txt`
2. Tokenization: Keras `Tokenizer` mapping unique words to integer indices.
3. N-gram Sequence Generation: Line-by-line sliding window creating input sequences of length 2 up to line length.
4. Pre-Padding: Sequence length uniform padding to 325 tokens (`maxlen=325`, `padding='pre'`).
5. Feature-Target Split:
   - Features (`X`): Sequence tokens up to index `t-1`
   - Target (`y`): Single integer class index at position `t`

---

## Training Configuration & Hyperparameters

- Optimizer: Adam (`torch.optim.Adam`)
- Learning Rate: 0.003
- Loss Function: CrossEntropyLoss (`torch.nn.CrossEntropyLoss`)
- Batch Size: 256
- Total Epochs: 40
- Data Loader: `torch.utils.data.DataLoader` with `shuffle=True`

---

## Project Structure

- `app.py`: Streamlit frontend providing interactive sequence generation and top-5 word candidate metrics.
- `train_gpu.py`: PyTorch training script optimized for CUDA execution on NVIDIA RTX 4050 GPU.
- `train.py`: TensorFlow/Keras training script alternative.
- `model.pkl`: Pickle file containing trained PyTorch model state dictionary, vocabulary mappings, and metadata.
- `tokenizer.pkl`: Pickled tokenizer instance.
- `config.json`: Model configuration parameters (sequence length, vocabulary size, hardware metadata).
- `dataset.txt`: Raw text dataset used for tokenization and sequence generation.

---

## Running the Application

### Option 1: Launch Web Application
Run the Streamlit frontend:
```bash
streamlit run app.py
```

### Option 2: Train Model on GPU
To retrain the PyTorch model on CUDA GPU:
```bash
python train.ipynb
```

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).

