
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import copy
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

a = 0.2
b = 0.2
c = 0.06
d = 0.2

n_inputs = 8
n_hidden = 3
epochs = 500

learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

torch.manual_seed(42)
np.random.seed(42)

x = np.arange(0, 40.1, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = np.array([
    y[i-n_inputs:i]
    for i in range(n_inputs, len(y))
])

Y = y[n_inputs:]

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

Y_train = Y[:split]
Y_test = Y[split:]

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

Y_train_scaled = scaler_Y.fit_transform(
    Y_train.reshape(-1, 1)
).ravel()

X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

Y_train_tensor = torch.tensor(
    Y_train_scaled, dtype=torch.float32
)

class JordanNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(n_inputs + 1, n_hidden)
        self.output = nn.Linear(n_hidden, 1)

    def forward_step(self, x, context):
        inputs = torch.cat((x, context.reshape(1)))

        hidden = torch.sigmoid(self.hidden(inputs))

        output = self.output(hidden)

        return output.squeeze()

    def forward_sequence(self, X):
        context = torch.zeros(1)
        predictions = []

        for row in X:
            output = self.forward_step(row, context)
            predictions.append(output)
            context = output.reshape(1)

        return torch.stack(predictions)

def evaluate(model, X):
    model.eval()

    with torch.no_grad():
        predictions = model.forward_sequence(X)

    return predictions.numpy()

best_error = float("inf")
best_rate = None
best_state = None
best_history = None

for rate in learning_rates:
    torch.manual_seed(42)

    model = JordanNetwork()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=rate
    )

    loss_history = []

    for epoch in range(epochs):
        model.train()

        optimizer.zero_grad()

        predictions = model.forward_sequence(
            X_train_tensor
        )

        loss = nn.MSELoss()(
            predictions,
            Y_train_tensor
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        model.eval()

        with torch.no_grad():
            updated_predictions = model.forward_sequence(
                X_train_tensor
            )

            current_error = nn.MSELoss()(
                updated_predictions,
                Y_train_tensor
            ).item()

        loss_history.append(current_error)

    if loss_history[-1] < best_error:
        best_error = loss_history[-1]
        best_rate = rate
        best_state = copy.deepcopy(model.state_dict())
        best_history = loss_history.copy()

model = JordanNetwork()
model.load_state_dict(best_state)
model.eval()

Y_train_pred_scaled = evaluate(
    model,
    X_train_tensor
)

Y_test_pred_scaled = evaluate(
    model,
    X_test_tensor
)

Y_train_pred = scaler_Y.inverse_transform(
    Y_train_pred_scaled.reshape(-1, 1)
).ravel()

Y_test_pred = scaler_Y.inverse_transform(
    Y_test_pred_scaled.reshape(-1, 1)
).ravel()

train_results = pd.DataFrame({
    "Эталонное значение": Y_train,
    "Полученное значение": Y_train_pred,
    "Отклонение": np.abs(Y_train - Y_train_pred)
})

test_results = pd.DataFrame({
    "Эталонное значение": Y_test,
    "Полученное значение": Y_test_pred,
    "Отклонение": np.abs(Y_test - Y_test_pred)
})

print("\nПараметры сети:")
print("Количество входов:", n_inputs)
print("Количество нейронов скрытого слоя:", n_hidden)
print("Количество эпох:", epochs)
print("Оптимальная скорость обучения alpha:", best_rate)

print("\nТАБЛИЦА 1. РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(train_results.head(30).round(6).to_string(index=False))

print("\nТАБЛИЦА 2. РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(test_results.head(30).round(6).to_string(index=False))

train_mse = mean_squared_error(
    Y_train,
    Y_train_pred
)

test_mse = mean_squared_error(
    Y_test,
    Y_test_pred
)

train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

train_mae = mean_absolute_error(
    Y_train,
    Y_train_pred
)

test_mae = mean_absolute_error(
    Y_test,
    Y_test_pred
)

print("\nОЦЕНКА КАЧЕСТВА НЕЙРОННОЙ СЕТИ")

print("\nОбучающая выборка:")
print("MSE =", round(train_mse, 6))
print("RMSE =", round(train_rmse, 6))
print("MAE =", round(train_mae, 6))

print("\nТестовая выборка:")
print("MSE =", round(test_mse, 6))
print("RMSE =", round(test_rmse, 6))
print("MAE =", round(test_mae, 6))

plt.figure(figsize=(10, 5))

plt.plot(
    Y_train,
    label="Эталонная функция"
)

plt.plot(
    Y_train_pred,
    "--",
    label="Прогноз ИНС"
)

plt.title("Прогнозируемая функция на участке обучения")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")
plt.grid()
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, epochs + 1),
    best_history,
    label="Ошибка обучения"
)

plt.title("Изменение ошибки в процессе обучения")
plt.xlabel("Итерация")
plt.ylabel("Среднеквадратичная ошибка (MSE)")
plt.grid()
plt.legend()
plt.tight_layout()

plt.show()
