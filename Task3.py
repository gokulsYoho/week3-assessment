import re
import numpy as np
import pandas as pd
import gensim.downloader as api
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

df = pd.read_csv("tickets.csv")
df["clean"] = df["text"].str.lower().apply(lambda s: re.sub(r"[^a-z\s]", "", s).strip())
df["tokens"] = df["clean"].str.split()

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

print(f"TF-IDF baseline: accuracy {accuracy_score(y_test, preds):.2f}, macro F1 {f1_score(y_test, preds, average='macro'):.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
for idx, cls_name in enumerate(pipe.named_steps["clf"].classes_):
    top10 = vocab[np.argsort(pipe.named_steps["clf"].coef_[idx])[-10:][::-1]]
    print(f"Top 10 ({cls_name}): {', '.join(top10)}")

glove = api.load("glove-wiki-gigaword-50")
for word in ["invoice", "server"]:
    nearest = [w for w, _ in glove.most_similar(word, topn=5)]
    print(f"5 nearest to '{word}': {nearest}")

analogy = glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)[0][0]
print(f"king - man + woman -> {analogy}")

def sentence_to_vec(text):
    vecs = [glove[w] for w in text.split() if w in glove]
    return np.mean(vecs, axis=0) if vecs else np.zeros(50)

X_train_emb = np.vstack([sentence_to_vec(t) for t in X_train])
X_test_emb = np.vstack([sentence_to_vec(t) for t in X_test])

emb_clf = LogisticRegression(max_iter=1000).fit(X_train_emb, y_train)
print(f"Averaged GloVe vectors accuracy: {accuracy_score(y_test, emb_clf.predict(X_test_emb)):.2f}")