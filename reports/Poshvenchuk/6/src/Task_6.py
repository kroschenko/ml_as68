import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# Фиксация сидов
torch.manual_seed(52)
np.random.seed(52)

# 1. Параметры
a, b, c, d = 0.2, 0.6, 0.05, 0.6
N_INPUTS = 10
N_HIDDEN = 4
ITERATIONS = 3000
x = np.linspace(0, 20, 200)
y = a * np.cos(b * x) + c * np.sin(d * x)

# 2. Формирование выборки
def make_dataset(data, window):
    X, Y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        Y.append(data[i+window])
    return np.array(X), np.array(Y).reshape(-1, 1)

X, Y = make_dataset(y, N_INPUTS)

# Разделение на Train и Test
train_split = int(len(X) * 0.8)
X_train, X_test = X[:train_split], X[train_split:]
Y_train, Y_test = Y[:train_split], Y[train_split:]
plot_idx = train_split + N_INPUTS

# Перевод в тензоры
X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
Y_test_t  = torch.tensor(Y_test, dtype=torch.float32)

# 3. Архитектура сети (Мультирекуррентная)
class MultiRecurrentNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Вход размерностью 2: [текущее значение x_t, предыдущий выход prev_y]
        self.linear_in = nn.Linear(2, N_HIDDEN)
        self.linear_h  = nn.Linear(N_HIDDEN, N_HIDDEN, bias=False)
        self.act = nn.Sigmoid()
        self.output = nn.Linear(N_HIDDEN, 1)

    def forward(self, x):
        h = torch.zeros(x.size(0), N_HIDDEN)
        prev_y = torch.zeros(x.size(0), 1)
        
        for t in range(x.size(1)):
            # Текущий вход + предыдущий выход
            input_t = torch.cat([x[:, t, :], prev_y], dim=1)
            # Сигмоида на скрытом слое
            h = self.act(self.linear_in(input_t) + self.linear_h(h))
            # Линейная функция на выходе
            prev_y = self.output(h)
            
        return prev_y

# 4. Обучение сети
alphas = [0.01, 0.05, 0.1, 0.2, 0.3]
best_alpha = None
best_err = float("inf")
best_model = None
losses = None

criterion = nn.MSELoss()

for alpha in alphas:
    torch.manual_seed(52)
    np.random.seed(52)
    
    model = MultiRecurrentNet()
    optimizer = optim.SGD(model.parameters(), alpha)
    curr_losses = []
    
    model.train()
    for _ in range(ITERATIONS):
        optimizer.zero_grad()
        y_pred = model(X_train_t)
        loss = criterion(y_pred, Y_train_t)
        loss.backward()
        optimizer.step()
        curr_losses.append(loss.item())
        
    train_err = curr_losses[-1]
    model.eval()
    with torch.no_grad():
        test_pred = model(X_test_t)
        test_err = criterion(test_pred, Y_test_t).item()
        
    print(f"alpha = {alpha} | train MSE = {train_err:.6f} | test MSE = {test_err:.6f}")
    
    if train_err < best_err:
        best_err = train_err
        best_alpha = alpha
        best_model = model
        losses = curr_losses

print(f"\nЛучшее значение alpha: {best_alpha}")
model = best_model

# 5. Оценка
model.eval()
with torch.no_grad():
    train_pred_orig = model(X_train_t).numpy().flatten()
    test_pred_orig  = model(X_test_t).numpy().flatten()

Y_train_orig = Y_train.flatten()
Y_test_orig  = Y_test.flatten()

# 6. Визуализация
plt.figure(figsize=(12, 6))
x_train_plot = x[N_INPUTS:plot_idx]
plt.plot(x_train_plot, Y_train_orig, color='lime', label='Эталон')
plt.plot(x_train_plot, train_pred_orig, color='crimson', linestyle='--', label='Прогноз', linewidth=1.0)
plt.title("График прогнозируемой функции на участке обучения")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(losses, color='crimson')
plt.title("График изменения ошибки в зависимости от итерации")
plt.xlabel("Итерация")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

# 7. Вывод таблиц
def print_table(orig, pred, title):
    df = pd.DataFrame({
        "Эталонное значение": orig,
        "Полученное значение": pred,
        "Отклонение": np.abs(orig - pred)
    })
    print(f"\n{title}:")
    print(df.head(9).round(4).to_string(index=False))

print_table(Y_train_orig, train_pred_orig, "Результаты обучения")
print_table(Y_test_orig, test_pred_orig, "Результаты прогнозирования")
