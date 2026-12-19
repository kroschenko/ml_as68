import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

a, b, c, d = 0.1, 0.5, 0.09, 0.5
L = 8
H = 3
epochs = 2000
lr = 0.03
test_frac = 0.25
N = 300

np.set_printoptions(suppress=True, precision=6)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', lambda v: f'{v:12.6f}')

x = np.linspace(0, 20 * np.pi, N)
y = a * np.cos(b * x) + c * np.sin(d * x)

split_idx = int(N * (1 - test_frac))
y_train_raw = y[:split_idx]
y_test_raw = y[split_idx:]
x_train_raw = x[:split_idx]
x_test_raw = x[split_idx:]

y_mean = y_train_raw.mean()
y_std = y_train_raw.std()

y_train_norm = (y_train_raw - y_mean) / y_std
y_test_norm = (y_test_raw - y_mean) / y_std

def make_dataset(y_series, L):
    X, Y = [], []
    for i in range(L, len(y_series)):
        X.append(y_series[i - L:i])
        Y.append(y_series[i])
    return np.array(X), np.array(Y).reshape(-1, 1)

X_train, Y_train_norm = make_dataset(y_train_norm, L)
X_test, Y_test_norm = make_dataset(y_test_norm, L)

Y_train_true = Y_train_norm * y_std + y_mean
Y_test_true = Y_test_norm * y_std + y_mean

x_train_targets = x_train_raw[L:]
x_test_targets = x_test_raw[L:]

def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_deriv(a_sig):
    return a_sig * (1.0 - a_sig)

rng = np.random.default_rng(42)
Wx = rng.normal(0.0, np.sqrt(1.0 / L), size=(L, H))
Wy = rng.normal(0.0, np.sqrt(1.0 / H), size=(1, H))
b1 = np.zeros((1, H))
W2 = rng.normal(0.0, np.sqrt(1.0 / H), size=(H, 1))
b2 = np.zeros((1, 1))

def forward_jordan(X, Wx, Wy, b1, W2, b2):
    T = X.shape[0]
    h_states = np.zeros((T + 1, H))
    y_prev_states = np.zeros((T + 1, 1))
    y_preds = np.zeros((T, 1))
    for t in range(T):
        x_t = X[t:t + 1]
        y_prev = y_prev_states[t:t + 1]
        z1 = x_t @ Wx + y_prev @ Wy + b1
        h_t = sigmoid(z1)
        h_states[t + 1] = h_t
        y_t = h_t @ W2 + b2
        y_preds[t] = y_t
        y_prev_states[t + 1] = y_t
    return y_preds, h_states, y_prev_states

loss_history = []
T = X_train.shape[0]

for epoch in range(1, epochs + 1):
    y_pred, h_states, y_prev_states = forward_jordan(X_train, Wx, Wy, b1, W2, b2)
    err = y_pred - Y_train_norm
    loss = np.mean(err ** 2)
    loss_history.append(loss)

    if epoch % 500 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d} | MSE={loss:.8f}")

    grad_out = 2.0 * err / T
    dW2 = h_states[1:].T @ grad_out
    db2 = np.sum(grad_out, axis=0, keepdims=True)

    dWx = np.zeros_like(Wx); dWy = np.zeros_like(Wy); db1 = np.zeros_like(b1)
    dh_next = np.zeros((1, H)); dy_next = np.zeros((1, 1))

    for t in reversed(range(T)):
        x_t = X_train[t:t + 1]
        h_t = h_states[t + 1:t + 2]
        y_prev = y_prev_states[t:t + 1]

        dh = grad_out[t:t + 1] @ W2.T + dh_next
        dz1 = dh * sigmoid_deriv(h_t)

        dWx += x_t.T @ dz1
        dWy += y_prev.T @ dz1
        db1 += dz1

        dy_prev = dz1 @ Wy.T + dy_next
        dy_next = dy_prev
        dh_next = dy_prev @ W2.T

    Wx -= lr * dWx; Wy -= lr * dWy; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

train_pred_norm, _, _ = forward_jordan(X_train, Wx, Wy, b1, W2, b2)
test_pred_norm,  _, _ = forward_jordan(X_test,  Wx, Wy, b1, W2, b2)

train_pred = train_pred_norm * y_std + y_mean
test_pred  = test_pred_norm  * y_std + y_mean

train_df = pd.DataFrame({
    "Эталонное значение": Y_train_true.flatten(),
    "Полученное значение": train_pred.flatten(),
    "Отклонение": (train_pred - Y_train_true).flatten()
})

test_df = pd.DataFrame({
    "Эталонное значение": Y_test_true.flatten(),
    "Полученное значение": test_pred.flatten(),
    "Отклонение": (test_pred - Y_test_true).flatten()
})

print("\n" + "=" * 60)
print("ТАБЛИЦА ОБУЧЕНИЯ")
print("=" * 60)
print(train_df.to_string(index=True))

print("\n" + "=" * 60)
print("ТАБЛИЦА ПРОГНОЗИРОВАНИЯ")
print("=" * 60)
print(test_df.to_string(index=True))

print("\n" + "=" * 60)
print("\nСреднее отклонение (train): %.6f" % np.mean(np.abs(train_df["Отклонение"])))
print("Среднее отклонение (test):  %.6f" % np.mean(np.abs(test_df["Отклонение"])))
print("Финальное MSE обучения:     %.6f" % loss_history[-1])

plt.figure(figsize=(10, 4))
plt.plot(x_train_targets, Y_train_true, label="Эталон (train)", color="black")
plt.plot(x_train_targets, train_pred, label="Сеть Джордана (train)", color="green", linestyle="--")
plt.title("График прогнозируемой функции на участке обучения")
plt.xlabel("x"); plt.ylabel("y")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(loss_history, color="red")
plt.title("Изменение ошибки MSE от итераций")
plt.xlabel("Итерация (эпоха)"); plt.ylabel("MSE")
plt.grid(True); plt.tight_layout()
plt.show()