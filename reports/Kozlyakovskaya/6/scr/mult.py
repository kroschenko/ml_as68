import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

x = np.arange(0.0, 100.0 + 1e-9, 0.1, dtype=np.float32)
y = 0.3 * np.cos(0.3 * x) + 0.07 * np.sin(0.3 * x)

# 2. Формирование обучающих примеров
window_size = 10

X_all = np.array([
    y[i-window_size:i]
    for i in range(window_size, len(y))
], dtype=np.float32)

target_all = np.array([
    y[i]
    for i in range(window_size, len(y))
], dtype=np.float32).reshape(-1, 1)

target_indices = np.arange(window_size, len(y))


# Разделение данных: 80% обучение, 20% тестирование
split_index = int(len(y) * 0.8)
train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train = torch.tensor(X_all[train_mask])
y_train = torch.tensor(target_all[train_mask])
X_test = torch.tensor(X_all[test_mask])
y_test = target_all[test_mask]


# 3. Мультирекуррентная нейронная сеть
class MultiRecurrentNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.hidden_input = nn.Linear(10, 4, bias=False)
        self.hidden_recurrent = nn.Linear(4, 4, bias=False)
        self.hidden_output_feedback = nn.Linear(1, 4)
        self.sigmoid = nn.Sigmoid()
        self.output = nn.Linear(4, 1)

    def step(self, x_t, hidden_state, output_state):

        hidden_sum = (
            self.hidden_input(x_t)
            + self.hidden_recurrent(hidden_state)
            + self.hidden_output_feedback(output_state)
        )

        new_hidden_state = self.sigmoid(hidden_sum)

        new_output_state = self.output(new_hidden_state)

        return new_output_state, new_hidden_state

    # Обработка последовательности
    def forward_sequence(
        self, inputs, hidden_state=None, output_state=None
    ):

        if hidden_state is None:
            hidden_state = inputs.new_zeros((1, 4))

        if output_state is None:
            output_state = inputs.new_zeros((1, 1))

        outputs = []

        for t in range(inputs.shape[0]):

            output_state, hidden_state = self.step(
                inputs[t:t+1],
                hidden_state,
                output_state
            )

            outputs.append(output_state)

        return torch.cat(outputs, dim=0), hidden_state, output_state


model = MultiRecurrentNet()

# Функция ошибки
criterion = nn.MSELoss()

# Оптимизатор
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
# 4. Обучение нейронной сети

epochs = 500
chunk_size = 50

loss_history = []

for epoch in range(epochs):

    model.train()

    hidden_state = torch.zeros((1, 4))
    output_state = torch.zeros((1, 1))

    total_loss = 0.0
    total_count = 0

    # Разбиваем последовательность на небольшие части
    for start in range(0, len(X_train), chunk_size):

        end = min(start + chunk_size, len(X_train))

        optimizer.zero_grad()

        output, hidden_state, output_state = model.forward_sequence(
            X_train[start:end],
            hidden_state,
            output_state
        )

        loss = criterion(output, y_train[start:end])

        loss.backward()

        # Ограничение величины градиента
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        count = end - start

        total_loss += loss.item() * count
        total_count += count

        # Отсоединяем состояния от предыдущего графа вычислений
        hidden_state = hidden_state.detach()
        output_state = output_state.detach()

    loss_history.append(total_loss / total_count)

# 5. Получение результатов

model.eval()

with torch.no_grad():

    # Прогноз на обучающей последовательности
    train_pred_t, hidden_state, output_state = model.forward_sequence(
        X_train
    )

    # Продолжаем последовательность на тестовых данных
    test_pred_t, _, _ = model.forward_sequence(
        X_test,
        hidden_state,
        output_state
    )

train_pred = train_pred_t.numpy().flatten()
test_pred = test_pred_t.numpy().flatten()

train_actual = y_train.numpy().flatten()
test_actual = y_test.flatten()

# 6. Формирование таблиц результатов

train_table = pd.DataFrame({

    "Эталонное значение": train_actual,
    "Полученное значение": train_pred,
    "Отклонение": train_actual - train_pred

})

test_table = pd.DataFrame({

    "Эталонное значение": test_actual,
    "Полученное значение": test_pred,
    "Отклонение": test_actual - test_pred

})

# Сохранение таблиц

train_table.to_csv(
    "multirecurrent_training_results.csv",
    index=False,
    encoding="utf-8-sig"
)

test_table.to_csv(
    "multirecurrent_forecast_results.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. График функции на участке обучения

train_x = x[target_indices[train_mask]]

plt.figure(figsize=(11, 5))

plt.plot(
    train_x,
    train_actual,
    label="Эталонная функция"
)

plt.plot(
    train_x,
    train_pred,
    label="Мультирекуррентная ИНС"
)

plt.title("Прогнозируемая функция на участке обучения")
plt.xlabel("x")
plt.ylabel("y")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("multirecurrent_training_plot.png", dpi=160)

plt.show()

# 8. График изменения ошибки

plt.figure(figsize=(11, 5))

plt.plot(
    range(1, epochs + 1),
    loss_history
)

plt.title("Изменение ошибки в зависимости от итерации")
plt.xlabel("Итерация (эпоха)")
plt.ylabel("Среднеквадратичная ошибка (MSE)")

plt.grid(True)
plt.tight_layout()

plt.savefig("multirecurrent_loss_plot.png", dpi=160)

plt.show()

# 9. График прогнозирования на тестовом участке

test_x = x[target_indices[test_mask]]

plt.figure(figsize=(11, 5))

plt.plot(
    test_x,
    test_actual,
    label="Эталонные значения"
)

plt.plot(
    test_x,
    test_pred,
    label="Прогноз мультирекуррентной ИНС"
)

plt.title("Результаты прогнозирования")
plt.xlabel("x")
plt.ylabel("y")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("multirecurrent_forecast_plot.png", dpi=160)

plt.show()

# 10. Вывод результатов

train_mse = np.mean((train_actual - train_pred) ** 2)
test_mse = np.mean((test_actual - test_pred) ** 2)

print("Результаты обучения:")
print("MSE:", train_mse)

print("\nРезультаты прогнозирования:")
print("MSE:", test_mse)

print("\nКоличество обучающих примеров:", len(train_table))
print("Количество тестовых примеров:", len(test_table))

print("\nПервые строки таблицы обучения:")
print(train_table.head(10))

print("\nПервые строки таблицы прогнозирования:")
print(test_table.head(10))
