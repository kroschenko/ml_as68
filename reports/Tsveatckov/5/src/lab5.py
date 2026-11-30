import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)
np.random.seed(42)

# Параметры варианта 9
a = 0.1
b = 0.3
c = 0.08
d = 0.3
x = np.arange(0, 150, 0.5)
y = a * np.cos(b * x) + c * np.sin(d * x)

WINDOW_SIZE = 10   # Кол-во входов ИНС
HIDDEN_SIZE = 4    # Кол-во НЭ в скрытом слое

def create_dataset(data, window_size):
    X, Y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        Y.append(data[i+window_size])
    return np.array(X), np.array(Y).reshape(-1, 1)

# Передаем сырые данные y (без нормирования, как в исходном коде)
X, Y = create_dataset(y, WINDOW_SIZE)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
Y_train, Y_test = Y[:train_size], Y[train_size:]
split_idx = train_size + WINDOW_SIZE

X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
Y_test_t = torch.tensor(Y_test, dtype=torch.float32)

# Архитектура многослойной ИНС с одним скрытым слоем (сигмоида) и линейным выходом
class RegressionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WINDOW_SIZE, HIDDEN_SIZE)
        self.sigmoid = nn.Sigmoid()
        self.fc2 = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.sigmoid(x)
        x = self.fc2(x)
        return x

model = RegressionMLP()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Обучение
epochs = 1000
loss_history = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(X_train_t)
    loss = criterion(y_pred, Y_train_t)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

# Оценка
model.eval()
with torch.no_grad():
    train_pred = model(X_train_t).numpy().flatten()
    test_pred = model(X_test_t).numpy().flatten()

Y_train_orig = Y_train.flatten()
Y_test_orig = Y_test.flatten()

# График прогнозируемой функции на участке обучения
plt.figure(figsize=(10, 5))
x_train_plot = x[WINDOW_SIZE:split_idx]
plt.plot(x_train_plot, Y_train_orig, color='black', label='Эталон (train)')
plt.plot(x_train_plot, train_pred, color='blue', linestyle='--', label='Модель (train)')
plt.title("График прогнозируемой функции на участке обучения (Вариант 9)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

# График изменения ошибки (MSE) от итерации
plt.figure(figsize=(10, 5))
plt.plot(loss_history, color='red')
plt.title("График изменения ошибки (MSE) от итерации (Вариант 9)")
plt.xlabel("Итерация")
plt.ylabel("Ошибка (MSE)")
plt.grid(True)
plt.show()

# Вывод таблиц результатов
def print_table(orig, pred, title):
    df = pd.DataFrame({
        "Эталонное значение": orig,
        "Полученное значение": pred,
        "Отклонение": np.abs(orig - pred)
    })
    print(f"\n--- {title} ---")
    print(df.head(10).round(4).to_string(index=False))

print_table(Y_train_orig, train_pred, "Результаты обучения")
print_table(Y_test_orig, test_pred, "Результаты прогнозирования")
