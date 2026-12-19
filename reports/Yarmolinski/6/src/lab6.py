
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathlib import Path
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

A = 0.2
B = 0.4
C = 0.09
D = 0.4

INPUT_SIZE = 6
HIDDEN_SIZE = 2

EPOCHS = 5000
PATIENCE = 300

ALPHAS = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.02]

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

OUT = Path("results_lab6")
OUT.mkdir(exist_ok=True)

x = np.linspace(0, 50, 1000)

y = A * np.cos(B * x) + C * np.sin(D * x)

X = []
target = []

for i in range(len(y) - INPUT_SIZE):
    X.append(y[i:i + INPUT_SIZE])
    target.append(y[i + INPUT_SIZE])

X = np.array(X)
target = np.array(target)

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = target[:split]
y_test = target[split:]

scaler = StandardScaler()

scaler.fit(y_train.reshape(-1, 1))

X_train_scaled = scaler.transform(
    X_train.reshape(-1, 1)
).reshape(X_train.shape)

X_test_scaled = scaler.transform(
    X_test.reshape(-1, 1)
).reshape(X_test.shape)

y_train_scaled = scaler.transform(
    y_train.reshape(-1, 1)
).ravel()

y_test_scaled = scaler.transform(
    y_test.reshape(-1, 1)
).ravel()


val_split = int(len(X_train) * 0.85)

X_fit = X_train_scaled[:val_split]
y_fit = y_train_scaled[:val_split]

X_val = X_train_scaled[val_split:]
y_val = y_train_scaled[val_split:]


def to_tensor(array):
    return torch.tensor(
        array,
        dtype=torch.float32,
        device=device
    )


class ElmanNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.input_layer = nn.Linear(1, HIDDEN_SIZE)
        self.recurrent_layer = nn.Linear(
            HIDDEN_SIZE, HIDDEN_SIZE
        )

        self.output_layer = nn.Linear(
            HIDDEN_SIZE, 1
        )

    def forward(self, x):

        batch_size = x.shape[0]

        h = torch.zeros(
            batch_size,
            HIDDEN_SIZE,
            device=x.device
        )

        for t in range(INPUT_SIZE):

            current_input = x[:, t:t + 1]

            h = torch.sigmoid(
                self.input_layer(current_input)
                + self.recurrent_layer(h)
            )

        return self.output_layer(h).squeeze(1)


def train_network(alpha, epochs=EPOCHS):

    model = ElmanNetwork().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=alpha
    )

    criterion = nn.MSELoss()

    tx = to_tensor(X_fit)
    ty = to_tensor(y_fit)

    vx = to_tensor(X_val)
    vy = to_tensor(y_val)

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    no_improvement = 0

    for epoch in range(epochs):

        model.train()

        optimizer.zero_grad()

        prediction = model(tx)

        loss = criterion(prediction, ty)

        loss.backward()

        optimizer.step()

        model.eval()

        with torch.no_grad():
            val_prediction = model(vx)
            val_loss = criterion(
                val_prediction, vy
            ).item()

        if not np.isfinite(val_loss):
            break

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch + 1

            best_state = deepcopy(model.state_dict())

            no_improvement = 0

        else:
            no_improvement += 1

        if no_improvement >= PATIENCE:
            break

    if best_state is None:
        return None

    model.load_state_dict(best_state)

    return model, best_loss, best_epoch


print("\nПОДБОР ПАРАМЕТРА ALPHA")

best_alpha = None
best_val_loss = float("inf")
best_epoch = 0

for alpha in ALPHAS:

    result = train_network(alpha)

    if result is None:
        print(f"Alpha={alpha}: обучение нестабильно")
        continue

    model, val_loss, epoch = result

    print(
        f"Alpha={alpha:<8} "
        f"Ошибка={val_loss:.8f} "
        f"Эпоха={epoch}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_alpha = alpha
        best_epoch = epoch

if best_alpha is None:
    raise RuntimeError("Не удалось обучить сеть")

print("\nЛучшее значение alpha:", best_alpha)
print("Минимальная ошибка:", best_val_loss)

model = ElmanNetwork().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=best_alpha
)

criterion = nn.MSELoss()

tx = to_tensor(X_train_scaled)
ty = to_tensor(y_train_scaled)

history = []

for epoch in range(best_epoch):

    model.train()

    optimizer.zero_grad()

    prediction = model(tx)

    loss = criterion(prediction, ty)

    loss.backward()

    optimizer.step()

    history.append(loss.item())

    if (epoch + 1) % 500 == 0:
        print(
            f"Эпоха {epoch + 1}/{best_epoch}, "
            f"Ошибка: {loss.item():.8f}"
        )


model.eval()

with torch.no_grad():

    train_pred_scaled = model(tx).numpy()

    test_pred_scaled = model(
        to_tensor(X_test_scaled)
    ).numpy()

# Обратная нормализация

train_pred = scaler.inverse_transform(
    train_pred_scaled.reshape(-1, 1)
).ravel()

test_pred = scaler.inverse_transform(
    test_pred_scaled.reshape(-1, 1)
).ravel()


scaler_x = StandardScaler()

X_train_mlp = scaler_x.fit_transform(X_train)
X_test_mlp = scaler_x.transform(X_test)

scaler_y = StandardScaler()

y_train_mlp = scaler_y.fit_transform(
    y_train.reshape(-1, 1)
).ravel()

mlp = MLPRegressor(
    hidden_layer_sizes=(HIDDEN_SIZE,),
    activation="logistic",
    solver="lbfgs",
    alpha=1e-6,
    max_iter=20000,
    random_state=42,
    tol=1e-10
)

mlp.fit(X_train_mlp, y_train_mlp)

mlp_pred_scaled = mlp.predict(X_test_mlp)

mlp_pred = scaler_y.inverse_transform(
    mlp_pred_scaled.reshape(-1, 1)
).ravel()


def calculate_metrics(real, predicted):

    return {
        "MSE": mean_squared_error(real, predicted),
        "MAE": mean_absolute_error(real, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(real, predicted)
        ),
        "R2": r2_score(real, predicted)
    }

elman_metrics = calculate_metrics(
    y_test, test_pred
)

mlp_metrics = calculate_metrics(
    y_test, mlp_pred
)

print("\nСРАВНЕНИЕ МОДЕЛЕЙ")

metrics = pd.DataFrame(
    [elman_metrics, mlp_metrics],
    index=["Элмана (ЛР6)", "MLP (ЛР5)"]
)

print(metrics)

metrics.to_csv(
    OUT / "comparison.csv",
    encoding="utf-8-sig"
)

train_table = pd.DataFrame({
    "Эталонное значение": y_train,
    "Полученное значение": train_pred,
    "Отклонение": np.abs(y_train - train_pred)
})

test_table = pd.DataFrame({
    "Эталонное значение": y_test,
    "Полученное значение": test_pred,
    "Отклонение": np.abs(y_test - test_pred)
})

train_table.to_csv(
    OUT / "training_results.csv",
    index=False,
    encoding="utf-8-sig"
)

test_table.to_csv(
    OUT / "prediction_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nПЕРВЫЕ 10 РЕЗУЛЬТАТОВ ОБУЧЕНИЯ")
print(train_table.head(10).to_string(index=False))

print("\nПЕРВЫЕ 10 РЕЗУЛЬТАТОВ ПРОГНОЗИРОВАНИЯ")
print(test_table.head(10).to_string(index=False))

plt.figure(figsize=(12, 6))

plt.plot(
    y_train,
    label="Эталонная функция"
)

plt.plot(
    train_pred,
    "--",
    label="Прогноз Элмана"
)

plt.title("Результаты обучения сети Элмана")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")

plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    OUT / "training.png",
    dpi=300
)

plt.figure(figsize=(12, 6))

plt.plot(history)

plt.title("Изменение ошибки при обучении")
plt.xlabel("Итерация")
plt.ylabel("MSE")

plt.grid()
plt.tight_layout()

plt.savefig(
    OUT / "error.png",
    dpi=300
)


plt.figure(figsize=(12, 6))

plt.plot(
    y_test,
    label="Эталонная функция"
)

plt.plot(
    test_pred,
    "--",
    label="Прогноз Элмана"
)

plt.plot(
    mlp_pred,
    ":",
    label="Прогноз MLP (ЛР5)"
)

plt.title("Сравнение результатов прогнозирования")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")

plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    OUT / "prediction_comparison.png",
    dpi=300
)


torch.save(
    model.state_dict(),
    OUT / "elman_model.pth"
)

print("\n================================")
print("ЛАБОРАТОРНАЯ РАБОТА №6")
print("ВАРИАНТ 10")
print("================================")

print("Тип сети: Элмана")
print("Архитектура: 6-2-1")
print("a =", A)
print("b =", B)
print("c =", C)
print("d =", D)
print("Лучшее alpha =", best_alpha)

print("\nРезультаты сохранены в папке:", OUT)

plt.show()
