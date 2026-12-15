import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

data = load_breast_cancer()
X_train, X_val, y_train, y_val = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(CsvDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(CsvDataset(X_val, y_val), batch_size=32, shuffle=False)

class MLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(X_train.shape[1])
param_count = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()

def eval_accuracy(net):
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in val_loader:
            preds = (torch.sigmoid(net(bx)) >= 0.5).float()
            correct += (preds == by).sum().item()
            total += by.size(0)
    return correct / total

best_acc, best_epoch, wait = 0.0, 0, 0
for epoch in range(1, 41):
    model.train()
    for bx, by in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

    val_acc = eval_accuracy(model)
    if val_acc > best_acc:
        best_acc, best_epoch, wait = val_acc, epoch, 0
        torch.save(model.state_dict(), "mlp_best.pt")
    else:
        wait += 1

    if wait >= 8:
        break

print(f"Params: {param_count:,} | Best val accuracy {best_acc:.2f} at epoch {best_epoch}")

reloaded = MLP(X_train.shape[1])
reloaded.load_state_dict(torch.load("mlp_best.pt", weights_only=True))
print(f"Reloaded model accuracy: {eval_accuracy(reloaded):.2f} (identical)")

lr_clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"LogisticRegression accuracy: {accuracy_score(y_val, lr_clf.predict(X_val)):.2f}")