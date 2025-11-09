# rag_spam_classifier.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Load same df
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df.rename(columns={"v1": "label", "v2": "text"})[["label", "text"]]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Train/test split
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

# Embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")
train_embeddings = embedder.encode(train_df["text"].tolist(), show_progress_bar=True, convert_to_numpy=True)
test_embeddings = embedder.encode(test_df["text"].tolist(), show_progress_bar=True, convert_to_numpy=True)

# Build FAISS index
dim = train_embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(train_embeddings)

# Retrieve k nearest neighbors
K = 5
D, I = index.search(test_embeddings, K)

# Aggregate neighbor info
features = []
for i, neighbors in enumerate(I):
    neighbor_labels = train_df.iloc[neighbors]["label"].values
    spam_ratio = np.mean(neighbor_labels)
    features.append([spam_ratio])
features = np.array(features)

# Train a simple classifier on retrieved features
clf = LogisticRegression()
clf.fit(np.array([[np.mean(train_df['label'])]]), [0])  # dummy init

y_pred = (features[:, 0] > 0.5).astype(int)
y_true = test_df["label"].values

acc = accuracy_score(y_true, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')

print(f"RAG-like Retrieval Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")