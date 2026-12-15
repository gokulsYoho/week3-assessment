import numpy as np
import torch
import matplotlib.pyplot as plt

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def softmax(z):
    z = np.array(z, dtype=float)
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
print("softmax([2.0, 1.0, 0.1]) =", np.round(softmax([2.0, 1.0, 0.1]), 3))

# Hand math: L = (1*2 + 0 - 10)^2 = 64 -> dL/dw = -32.0, dL/db = -16.0
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
loss = (w * 2.0 + b - 10.0) ** 2
loss.backward()
print(f"Autograd: w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train_xor(lr=0.5, epochs=5000):
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, 0.8, (2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 0.8, (4, 1))
    b2 = np.zeros((1, 1))
    losses = []
    
    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        y_hat = sigmoid(a1 @ W2 + b2)
        losses.append(cross_entropy(y, y_hat))

        dz2 = (y_hat - y) / 4.0
        W2 -= lr * (a1.T @ dz2)
        b2 -= lr * np.sum(dz2, axis=0, keepdims=True)

        dz1 = (dz2 @ W2.T) * (z1 > 0)
        W1 -= lr * (X.T @ dz1)
        b1 -= lr * np.sum(dz1, axis=0, keepdims=True)
    
    preds = sigmoid(relu(X @ W1 + b1) @ W2 + b2).ravel()
    return losses, preds

loss_ok, preds_ok = train_xor(lr=0.5)
loss_slow, _ = train_xor(lr=0.01)
loss_div, _ = train_xor(lr=5.0)

print("XOR predictions after training:", np.round(preds_ok, 2))

plt.figure(figsize=(8, 4))
plt.plot(loss_ok, label="lr = 0.5 (converges)")
plt.plot(loss_slow, label="lr = 0.01 (slow learning)")
plt.plot(loss_div, label="lr = 5.0 (divergence)")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("XOR 2-4-1 Loss Curves")
plt.legend()
plt.tight_layout()
plt.savefig("task1_loss.png")

print("""
Dropout: Randomly zeros a fraction of neuron outputs during training so the network cannot depend on single neurons. This reduces overfitting on unseen data.
BatchNorm: Normalizes layer inputs across each mini-batch to keep mean and variance stable. This speeds up training and prevents unstable gradients.
Early Stopping: Monitors validation accuracy/loss after each epoch and stops training when improvement stalls. This saves the best weights before memorizing noise.
""")