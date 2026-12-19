import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, mean_absolute_error

torch.manual_seed(42)
np.random.seed(42)

# данные
a, b, c, d = 0.2, 0.2, 0.06, 0.2
x = np.arange(0, 150, 0.5)  
y = a * np.cos(b * x) + c * np.sin(d * x)

WINDOW_SIZE = 8

def create_dataset(data, window_size):
    X, Y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        Y.append(data[i+window_size])
    return np.array(X), np.array(Y).reshape(-1, 1)

# формирование датасета
X, Y = create_dataset(y, WINDOW_SIZE)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
Y_train, Y_test = Y[:train_size], Y[train_size:]
split_idx = train_size + WINDOW_SIZE

X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
Y_test_t = torch.tensor(Y_test, dtype=torch.float32)

# архитектура Джордана
class JordanRNN(nn.Module):
    def __init__(self, hidden_size=3):
        super().__init__()
        self.fc_x = nn.Linear(1, hidden_size)
        self.fc_c = nn.Linear(1, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.fc_out = nn.Linear(hidden_size, 1)

    def forward(self, x_seq):
        batch_size, seq_len, _ = x_seq.size()
        y_prev = torch.zeros(batch_size, 1).to(x_seq.device)
        
        for t in range(seq_len):
            x_t = x_seq[:, t, :] 
            # формула Джордана
            h_t = self.sigmoid(self.fc_x(x_t) + self.fc_c(y_prev))
            y_prev = self.fc_out(h_t)
            
        return y_prev


alphas_to_test = [0.1, 0.05, 0.01, 0.005, 0.001]
best_alpha = None
best_loss = float('inf')
best_model = None
epochs = 200

print("Подбор скорости обучения (alpha):")
for alpha in alphas_to_test:
    model = JordanRNN()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=alpha)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        y_pred = model(X_train_t)
        loss = criterion(y_pred, Y_train_t)
        loss.backward()
        optimizer.step()
        
    model.eval()
    with torch.no_grad():
        test_pred = model(X_test_t)
        test_loss = criterion(test_pred, Y_test_t).item()
        
    print(f"  Alpha = {alpha:<6} | Test MSE = {test_loss:.6f}")
    
    if test_loss < best_loss:
        best_loss = test_loss
        best_alpha = alpha
        best_model = model

print(f"\nЛучшая альфа: {best_alpha}")

print(f"\nОбучение финальной модели (alpha={best_alpha}, 1000 эпох)...")
final_model = JordanRNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(final_model.parameters(), lr=best_alpha)
loss_history = []

for epoch in range(1000):
    final_model.train()
    optimizer.zero_grad()
    y_pred = final_model(X_train_t)
    loss = criterion(y_pred, Y_train_t)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

final_model.eval()
with torch.no_grad():
    train_pred = final_model(X_train_t).numpy().flatten()
    test_pred = final_model(X_test_t).numpy().flatten()

Y_train_orig = Y_train.flatten()
Y_test_orig = Y_test.flatten()

mse = mean_squared_error(Y_train_orig, train_pred)
mae = mean_absolute_error(Y_train_orig, train_pred)
print(f"\nМетрики на Train: MSE = {mse:.6f}, MAE = {mae:.6f}")

plt.figure(figsize=(10, 5))
x_train_plot = x[WINDOW_SIZE:split_idx]
plt.plot(x_train_plot, Y_train_orig, color='black', label='Эталон (train)')
plt.plot(x_train_plot, train_pred, color='blue', linestyle='--', label='Модель Джордана')
plt.title(f"График прогнозируемой функции (Сеть Джордана, α={best_alpha})")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(loss_history, color='red')
plt.title("График изменения ошибки (MSE) от итерации")
plt.xlabel("Итерация")
plt.ylabel("Ошибка (MSE)")
plt.grid(True)
plt.show()

def print_table(orig, pred, title):
    df = pd.DataFrame({
        "Эталонное значение": orig,
        "Полученное значение": pred,
        "Отклонение": np.abs(orig - pred)
    })
    print(f"\n--- {title} ---")
    print(df.head(10).round(4).to_string(index=False))

print_table(Y_train_orig, train_pred, "Результаты обучения (Train)")
print_table(Y_test_orig, test_pred, "Результаты прогнозирования (Test)")