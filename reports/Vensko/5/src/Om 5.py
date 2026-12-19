import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.neural_network import MLPRegressor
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

model = MLPRegressor(
    hidden_layer_sizes=(n_hidden,),
    activation='logistic',
    solver='adam',
    learning_rate_init=0.01,
    max_iter=epochs,
    n_iter_no_change=epochs + 1,
    tol=1e-8,
    random_state=42
)

model.fit(X_train_scaled, Y_train_scaled)

Y_train_pred_scaled = model.predict(X_train_scaled)
Y_test_pred_scaled = model.predict(X_test_scaled)

Y_train_pred = scaler_Y.inverse_transform(
    Y_train_pred_scaled.reshape(-1, 1)
).ravel()

Y_test_pred = scaler_Y.inverse_transform(
    Y_test_pred_scaled.reshape(-1, 1)
).ravel()

train_results = pd.DataFrame({
    'Исходное значение': Y_train,
    'Результат сети': Y_train_pred,
    'Абсолютная ошибка': np.abs(Y_train - Y_train_pred)
})

test_results = pd.DataFrame({
    'Исходное значение': Y_test,
    'Результат сети': Y_test_pred,
    'Абсолютная ошибка': np.abs(Y_test - Y_test_pred)
})

print("ТАБЛИЦА 1. РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(train_results.head(30).round(6).to_string(index=False))

print("\nТАБЛИЦА 2. РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(test_results.head(30).round(6).to_string(index=False))

train_mse = mean_squared_error(Y_train, Y_train_pred)
test_mse = mean_squared_error(Y_test, Y_test_pred)

train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

train_mae = mean_absolute_error(Y_train, Y_train_pred)
test_mae = mean_absolute_error(Y_test, Y_test_pred)

print("\nОЦЕНКА КАЧЕСТВА НЕЙРОННОЙ СЕТИ")

print("Обучающая выборка:")
print("MSE =", round(train_mse, 6))
print("RMSE =", round(train_rmse, 6))
print("MAE =", round(train_mae, 6))

print("\nТестовая выборка:")
print("MSE =", round(test_mse, 6))
print("RMSE =", round(test_rmse, 6))
print("MAE =", round(test_mae, 6))

plt.figure(figsize=(10, 5))
plt.plot(Y_train, label='Исходная функция')
plt.plot(Y_train_pred, '--', label='Результат нейронной сети')
plt.title('Сопоставление исходных и прогнозируемых значений')
plt.xlabel('Номер наблюдения')
plt.ylabel('Значение функции')
plt.grid()
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(model.loss_curve_) + 1),
    model.loss_curve_,
    label='Ошибка обучения'
)
plt.title('Динамика изменения ошибки нейронной сети')
plt.xlabel('Количество итераций')
plt.ylabel('Значение ошибки')
plt.grid()
plt.legend()
plt.tight_layout()

plt.show()
