import os
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline

SAVE_DIR = "saved_distilbert"
MODEL_NAME = "distilbert-base-uncased"

def run_task4_experiments():
    # 1. DistilBERT tokenizer output for 2 sentences
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    for sent in ["I was charged twice today.", "Server API is down."]:
        enc = tok(sent)
        print("\nSentence:", sent)
        print("Tokens:", tok.convert_ids_to_tokens(enc["input_ids"]))
        print("Input IDs:", enc["input_ids"])
        print("Attention Mask:", enc["attention_mask"])

    # 2. Sentiment-analysis and NER pipelines on 3 sentences each (using distilbert-base-uncased)
    sent_pipe = pipeline("sentiment-analysis", model=MODEL_NAME)
    print("\nSentiment Pipeline:", sent_pipe([
        "I love this service", "The app crashed again", "Support was very helpful"
    ]))

    ner_pipe = pipeline("ner", model=MODEL_NAME, aggregation_strategy="simple")
    for sent in ["Vijay works at Yoho in Chennai.", "Sundar Pichai leads Google.", "I live in Vellore India."]:
        print("NER Pipeline:", ner_pipe(sent))

    # 3. Fine-tune distilbert-base-uncased & compare with TF-IDF baseline
    df = pd.read_csv("tickets.csv")
    df["clean"] = df["text"].str.lower().str.strip()
    labels = sorted(df["category"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}
    df["label"] = df["category"].map(label2id)

    tr_df, te_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    t0 = time.time()
    tfidf_pipe = Pipeline([("tfidf", TfidfVectorizer(stop_words="english")), ("clf", LogisticRegression(max_iter=1000))])
    tfidf_pipe.fit(tr_df["clean"], tr_df["label"])
    base_train_t = time.time() - t0

    t1 = time.time()
    base_preds = tfidf_pipe.predict(te_df["clean"])
    base_inf_ms = ((time.time() - t1) / len(te_df)) * 1000

    tok_fn = lambda b: tok(b["clean"], truncation=True, padding="max_length", max_length=64)
    tr_ds = Dataset.from_pandas(tr_df[["clean", "label"]]).map(tok_fn, batched=True)
    te_ds = Dataset.from_pandas(te_df[["clean", "label"]]).map(tok_fn, batched=True)

    bert = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id)
    args = TrainingArguments(output_dir="./tmp_bert", num_train_epochs=2, per_device_train_batch_size=16, eval_strategy="epoch", save_strategy="no", report_to="none")
    trainer = Trainer(
        model=bert,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=te_ds,
        compute_metrics=lambda p: {"accuracy": accuracy_score(p[1], np.argmax(p[0], -1)), "macro_f1": f1_score(p[1], np.argmax(p[0], -1), average="macro")},
    )

    t2 = time.time()
    trainer.train()
    bert_train_t = time.time() - t2
    res = trainer.evaluate(te_ds)

    bert.eval()
    dev = next(bert.parameters()).device
    t3 = time.time()
    with torch.no_grad():
        for s in te_df["clean"]:
            _ = bert(**tok(s, return_tensors="pt", truncation=True, max_length=64).to(dev))
    bert_inf_ms = ((time.time() - t3) / len(te_df)) * 1000

    bert.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)

    print("\n| Model | Accuracy | Macro F1 | Training Time | Inference Time |")
    print("|---|---|---|---|---|")
    print(f"| TF-IDF + LogisticRegression | {accuracy_score(te_df['label'], base_preds):.2f} | {f1_score(te_df['label'], base_preds, average='macro'):.2f} | {base_train_t:.2f}s | {base_inf_ms:.2f} ms |")
    print(f"| Fine-tuned DistilBERT | {res['eval_accuracy']:.2f} | {res['eval_macro_f1']:.2f} | {bert_train_t:.2f}s | {bert_inf_ms:.2f} ms |")

    print("""
BERT vs GPT:
1. BERT is an encoder-only Transformer that uses bidirectional attention to read both left and right context simultaneously.
2. GPT is a decoder-only Transformer that uses causal attention to predict the next token from left to right.
3. BERT excels at text understanding tasks such as classification, sentiment analysis, and named entity recognition.
4. GPT excels at text generation tasks such as chatbots, summarization, and code completion.
5. For this customer ticket classification task, DistilBERT (BERT family) is the right choice because we need accurate class labels rather than generated paragraphs.
""")

# 4. FastAPI POST /predict app (loaded once when running: uvicorn task4:app --reload)
app = FastAPI(title="Week 3 Assessment Task 4 API")
_api_tok = None
_api_model = None

if os.path.exists(SAVE_DIR):
    _api_tok = AutoTokenizer.from_pretrained(SAVE_DIR)
    _api_model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
    _api_model.eval()

class PredictIn(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Empty text is not allowed")
        return v.strip()

@app.get("/")
def root():
    return {"message": "Task 4 API running. Open /docs to test POST /predict."}

@app.post("/predict")
def predict(req: PredictIn):
    inputs = _api_tok(req.text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        probs = torch.softmax(_api_model(**inputs).logits, dim=-1).squeeze(0)
        conf, idx = torch.max(probs, dim=-1)
    return {
        "label": _api_model.config.id2label[idx.item()],
        "confidence": round(float(conf.item()), 2),
    }

if __name__ == "__main__":
    run_task4_experiments()
