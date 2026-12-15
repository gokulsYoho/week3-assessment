# Week 3 - Weekly Assessment (Deep Learning + NLP)
​
## Overview & Files
- `task1.py`: NumPy 2-4-1 XOR neural network (`lr=0.5`, 5000 epochs), activation/loss functions (`relu`, `sigmoid`, `softmax`, `mse`, `cross_entropy`), manual vs PyTorch autograd check (`w.grad = -32.0`, `b.grad = -16.0`), and learning rate loss curve (`task1_loss.png`).
- `task2.py`: PyTorch `CsvDataset` + `DataLoader` (`batch_size=32`, `shuffle=True`), `MLP` (`Linear`, `BatchNorm1d`, `ReLU`, `Dropout`), 40-epoch Adam training with early stopping, `state_dict` save/reload check, and scikit-learn `LogisticRegression` comparison.
- `task3.py`: Text cleaning on 540 labelled support tickets (`tickets.csv`), `TfidfVectorizer` + `LogisticRegression` baseline (accuracy, macro F1, confusion matrix, top 10 words per class), and `glove-wiki-gigaword-50` nearest words, `king - man + woman -> queen`, and averaged word vector comparison.
- `task4.py`: `distilbert-base-uncased` tokenizer output, sentiment/NER pipelines, fine-tuned `distilbert-base-uncased` comparison table against TF-IDF, and FastAPI `POST /predict` server with Pydantic validation (`422` on empty text).
​
## Task 1: Regularisation & Training Controls
- **Dropout:** Randomly disables a fraction of neuron outputs during training so the network cannot depend on single neurons, reducing overfitting on unseen data.
- **BatchNorm:** Normalizes layer inputs across each mini-batch to stabilize mean and variance, speeding up training and preventing unstable gradients.
- **Early Stopping:** Monitors validation accuracy/loss after each epoch and stops training when improvement stalls, saving the best generalizing weights before memorizing noise.
​
## Task 4: BERT (Encoder) vs GPT (Decoder)
- **BERT (Encoder):** Uses bidirectional attention to read both left and right context together, making it ideal for understanding tasks like text classification and NER.
- **GPT (Decoder):** Uses causal left-to-right attention to predict the next token, making it ideal for text generation tasks like chatbots and summarization.
- **Choice for This Task:** Fine-tuned DistilBERT (BERT encoder family) is the right choice here because classifying customer tickets requires understanding the full sentence context and returning a label with confidence rather than generating new text.
​
## How to Run
```bash
pip install numpy pandas matplotlib scikit-learn gensim torch transformers datasets fastapi uvicorn httpx
python task1.py
python task2.py
python task3.py
python task4.py
uvicorn task4:app --reload
```
​
## Example `curl` Request (`POST /predict`)
```bash
curl -X POST http://127.0.0 \
  -H "Content-Type: application/json" \
  -d '{"text": "I was charged twice"}'
```