import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

torch.manual_seed(42)
np.random.seed(42)

a = 0.1
b = 0.1
c = 0.05
d = 0.1

n_inputs = 6
n_hidden = 2
epochs = 1000
learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

x = np.linspace(0, 500, 2000)
y = a * np.cos(b * x) + c * np.sin(d * x)

x_data = []
y_data = []
x_target = []

for i in range(len(y) - n_inputs):
    x_data.append(y[i:i + n_inputs])
    y_data.append(y[i + n_inputs])
    x_target.append(x[i + n_inputs])

x_data = np.array(x_data)
y_data = np.array(y_data).reshape(-1, 1)
x_target = np.array(x_target)

X_train_val, X_test, Y_train_val, Y_test, x_train_val, x_test = train_test_split(
    x_data, y_data, x_target, test_size=0.15, random_state=42, shuffle=False
)
X_train, X_val, Y_train, Y_val, x_train, x_val = train_test_split(
    X_train_val, Y_train_val, x_train_val, test_size=0.176, random_state=42, shuffle=False
)

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
Y_train_scaled = scaler_Y.fit_transform(Y_train)
X_val_scaled = scaler_X.transform(X_val)
Y_val_scaled = scaler_Y.transform(Y_val)
X_test_scaled = scaler_X.transform(X_test)

X_train_t = torch.FloatTensor(X_train_scaled).unsqueeze(-1)
Y_train_t = torch.FloatTensor(Y_train_scaled)
X_val_t = torch.FloatTensor(X_val_scaled).unsqueeze(-1)
Y_val_t = torch.FloatTensor(Y_val_scaled)
X_test_t = torch.FloatTensor(X_test_scaled).unsqueeze(-1)


class ElmanRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ElmanRNN, self).__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size, hidden_size)
        self.h2h = nn.Linear(hidden_size, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        batch_size = x.size(0)
        h = torch.zeros(batch_size, self.hidden_size).to(x.device)
        for t in range(x.size(1)):
            x_t = x[:, t, :]
            h = self.sigmoid(self.i2h(x_t) + self.h2h(h))
        out = self.output(h)
        return out


def train_model(lr):
    torch.manual_seed(42)
    model = ElmanRNN(input_size=1, hidden_size=n_hidden)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(
        TensorDataset(X_train_t, Y_train_t), batch_size=32, shuffle=True
    )
    train_loss_history = []
    val_loss_history = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_Y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_Y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_loss_history.append(epoch_loss / len(train_loader))
        model.eval()
        with torch.no_grad():
            val_loss_history.append(criterion(model(X_val_t), Y_val_t).item())
    model.eval()
    with torch.no_grad():
        final_train_mse = criterion(model(X_train_t), Y_train_t).item()
        test_pred_scaled = model(X_test_t).numpy()
    test_pred = scaler_Y.inverse_transform(test_pred_scaled)
    test_mse = mean_squared_error(Y_test, test_pred)
    return model, train_loss_history, val_loss_history, final_train_mse, test_mse


best_rate = learning_rates[0]
best_error = float("inf")
best_model = None
best_train_hist = None
best_val_hist = None
summary = []

for rate in learning_rates:
    model, tr_hist, va_hist, train_mse, test_mse = train_model(rate)
    summary.append((rate, train_mse, va_hist[-1], test_mse))
    print(rate, train_mse, va_hist[-1], test_mse)
    if train_mse < best_error:
        best_error = train_mse
        best_rate = rate
        best_model = model
        best_train_hist = tr_hist
        best_val_hist = va_hist

model = best_model
model.eval()

with torch.no_grad():
    train_pred_scaled = model(X_train_t).numpy()
    test_pred_scaled = model(X_test_t).numpy()

train_pred = scaler_Y.inverse_transform(train_pred_scaled)
test_pred = scaler_Y.inverse_transform(test_pred_scaled)

train_error = np.abs(Y_train - train_pred)
test_error = np.abs(Y_test - test_pred)

training_results = pd.DataFrame({
    "Эталонное значение": Y_train.ravel(),
    "Полученное значение": train_pred.ravel(),
    "Отклонение": train_error.ravel()
})

forecast_results = pd.DataFrame({
    "Эталонное значение": Y_test.ravel(),
    "Полученное значение": test_pred.ravel(),
    "Отклонение": test_error.ravel()
})

print("Результаты обучения:")
print(training_results.to_string(index=False))

print("\nРезультаты прогнозирования:")
print(forecast_results.to_string(index=False))

print("\nЛучшее значение скорости обучения:", best_rate)
print("Среднеквадратичная ошибка обучения:", mean_squared_error(Y_train, train_pred))
print("Среднеквадратичная ошибка прогнозирования:", mean_squared_error(Y_test, test_pred))

training_results.to_csv("training_results.csv", index=False, sep=";", decimal=",")
forecast_results.to_csv("forecast_results.csv", index=False, sep=";", decimal=",")

plt.figure(figsize=(10, 5))
plt.plot(Y_train, label="Эталонная функция")
plt.plot(train_pred, label="Прогноз РНС", linestyle="dashed")
plt.title("Прогнозируемая функция на участке обучения")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")
plt.legend()
plt.grid()
plt.savefig("training_graph.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(best_train_hist, label="Обучающая выборка")
plt.plot(best_val_hist, label="Валидационная выборка")
plt.yscale("log")
plt.title("Изменение ошибки в процессе обучения")
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.legend()
plt.grid()
plt.savefig("error_graph.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(Y_test, label="Эталонная функция")
plt.plot(test_pred, label="Прогноз РНС", linestyle="dashed")
plt.title("Прогнозируемая функция на участке прогнозирования")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")
plt.legend()
plt.grid()
plt.savefig("forecast_graph.png")
plt.show()