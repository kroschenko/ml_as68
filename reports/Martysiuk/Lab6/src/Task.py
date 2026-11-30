import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


torch.manual_seed(52)
np.random.seed(52)

# 1. Параметры варианта

a, b, c, d = 0.2, 0.6, 0.05, 0.6

N_INPUTS = 10          
HIDDEN_NEURONS = 4     
ITERATIONS = 3000
LR = 0.05


x = np.arange(0, 150, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

# 2. Формирование выборки

def make_dataset(data, window):
    X, Y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i + window])
        Y.append(data[i + window])
    return np.array(X), np.array(Y).reshape(-1, 1)

X, Y = make_dataset(y, N_INPUTS)

train_split = int(len(X) * 0.8)

X_train, X_test = X[:train_split], X[train_split:]
Y_train, Y_test = Y[:train_split], Y[train_split:]

plot_idx = train_split + N_INPUTS

X_train_t = torch.tensor(X_train, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
Y_test_t = torch.tensor(Y_test, dtype=torch.float32)


# 3. Архитектура мультирекуррентной РНС

class MultiRecurrentNet(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_to_hidden = nn.Linear(input_size, hidden_size)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size)
        self.output_to_hidden = nn.Linear(1, hidden_size)
        self.hidden_to_output = nn.Linear(hidden_size, 1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
   
        batch_size = x.size(0)

        h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        y_prev = torch.zeros(batch_size, 1, device=x.device)


        steps = 3  

        for _ in range(steps):
            hidden_input = self.input_to_hidden(x)
            hidden_rec = self.hidden_to_hidden(h)
            output_rec = self.output_to_hidden(y_prev)

            h = self.activation(hidden_input + hidden_rec + output_rec)
            y_prev = self.hidden_to_output(h)

        return y_prev

model = MultiRecurrentNet(N_INPUTS, HIDDEN_NEURONS)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=LR)


# 4. Цикл обучения

loss_history = []

model.train()
for epoch in range(ITERATIONS):
    optimizer.zero_grad()

    y_pred = model(X_train_t)
    loss = criterion(y_pred, Y_train_t)

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())


# 5. Оценка результатов

model.eval()
with torch.no_grad():
    train_pred = model(X_train_t).numpy().flatten()
    test_pred = model(X_test_t).numpy().flatten()

Y_train_orig = Y_train.flatten()
Y_test_orig = Y_test.flatten()


# 6. Визуализация

plt.figure(figsize=(12, 6))
x_train_plot = x[N_INPUTS:plot_idx]

plt.plot(x_train_plot, Y_train_orig, color='lime', label='Эталон')
plt.plot(x_train_plot, train_pred, color='crimson', linestyle='--',
         label='Прогноз РНС', linewidth=1.0)

plt.title("График прогнозируемой функции на участке обучения")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(loss_history, color='crimson')
plt.title("График изменения ошибки в зависимости от итерации")
plt.xlabel("Итерация")
plt.ylabel("MSE")
plt.grid(True)
plt.tight_layout()
plt.show()


# 7. Таблицы результатов

def print_table(orig, pred, title):
    df = pd.DataFrame({
        "Эталонное значение": orig,
        "Полученное значение": pred,
        "Отклонение": np.abs(orig - pred)
    })
    print(f"\n{title}:")
    print(df.head(30).round(4).to_string(index=False))
    return df

df_train = print_table(Y_train_orig, train_pred, "Результаты обучения")
df_test = print_table(Y_test_orig, test_pred, "Результаты прогнозирования")


print("\nСреднее отклонение на обучении:", np.mean(np.abs(Y_train_orig - train_pred)))
print("Среднее отклонение на прогнозе:", np.mean(np.abs(Y_test_orig - test_pred)))

# 8. Сравнение с ЛР5

print("\nСравнение с ЛР5:")
print("В ЛР5 использовалась нелинейная ИНС без рекуррентных связей.")
print("В ЛР6 реализована мультирекуррентная РНС: скрытое состояние")
print("передаётся между шагами, а также добавлены связи выход->скрытый слой.")
print("Рекуррентная сеть лучше учитывает временную зависимость ряда.")