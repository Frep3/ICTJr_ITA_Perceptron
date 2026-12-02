import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Carregamento e embaralhamento dos dados
dados = pd.read_csv("dataset/prepared/dicas/train_normal.csv")
dados = dados.sample(frac=1, random_state=42).reset_index(drop=True)

# Configuração da reprodutibilidade
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Configurações dos gráficos
plt.rcParams["figure.figsize"] = (8, 4.5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


# Calcula a saída do modelo a partir das entradas e dos pesos
def prever(X, w):
    return X @ w


# Executa uma época de treinamento e calcula o MSE
def uma_epoca(X, y, w, lr):

    w = w.copy()
    for i in range(len(y)):
        erros = np.zeros(len(y[i]))
        for j in range(len(y[i])):
            z = X[i][j] @ w
            y_hat = z
            erro = y[i][j] - y_hat
            erros[j] = erro

        # Atualização dos pesos com base no gradiente médio do batch
        gradiente = X[i].T @ erros / len(y[i])
        w = w + lr * gradiente

    # Cálculo do erro quadrático médio após a atualização dos pesos
    size = 0
    pos = 0
    for i in range(len(y)):
        size += len(y[i])

    erros = np.zeros(size)
    for i in range(len(y)):
        for j in range(len(y[i])):
            z = X[i][j] @ w
            y_hat = z
            erro = y[i][j] - y_hat
            erros[pos] = erro
            pos += 1

    mse = np.mean(erros**2)

    return w, mse


# Treinamento do modelo com armazenamento do histórico de erros e pesos
def treinar_perceptron(X, y, lr=0.0001, n_epocas=500, seed=0, verbose=False):

    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, size=X[0].shape[1])

    hist_erros = []
    hist_pesos = [w.copy()]

    for ep in range(n_epocas):
        w, mse = uma_epoca(X, y, w, lr)

        hist_erros.append(mse)
        hist_pesos.append(w.copy())

        # Interrompe o treinamento caso o erro atinja o limite definido
        if mse <= 0.05:
            break

    return w, hist_erros, hist_pesos


# Preparação das entradas e da variável alvo
info = dados.select_dtypes(include=[np.number])
info = info.drop(columns=["a"], errors="ignore").to_numpy()

# Adição da coluna de bias
info = np.column_stack([info, np.ones(len(info))])

answr = np.array(dados["a"])


# Divisão dos dados em batches
batch_size = 32

batches_info = []
batches_answr = []

for inicio in range(0, len(info), batch_size):
    fim = inicio + batch_size

    batches_info.append(info[inicio:fim])
    batches_answr.append(answr[inicio:fim])


# Treinamento do modelo
w_and, hist_and, pesos_and = treinar_perceptron(
    batches_info, batches_answr, lr=0.0001, n_epocas=500, seed=SEED, verbose=True
)

print("\nPesos finais:", np.round(w_and, 3))


# Avaliação do modelo utilizando o conjunto de treinamento
erros = np.zeros(len(answr))

for i in range(len(info)):
    z = info[i] @ w_and
    erros[i] = answr[i] - z

print(f"MSE: {np.mean(erros**2):.3f}")


# Gráfico da evolução do erro durante o treinamento (MSE)
plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(hist_and) + 1),
    hist_and,
    color="red",
    marker="o",
    markersize=4,
    linestyle="-",
    linewidth=1.5,
    label="MSE",
)

plt.xlabel("Época")
plt.ylabel("MSE")
plt.title("Evolução do erro durante o treinamento")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()


# Gráfico da evolução dos pesos durante o treinamento
pesos = np.array(pesos_and)

nomes_pesos = [
    "w_" + coluna
    for coluna in dados.select_dtypes(include=[np.number])
    .drop(columns=["a"], errors="ignore")
    .columns
]
nomes_pesos.append("bias")

# Configuração dos marcadores e estilos das linhas
marcadores = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]
estilos = ["-", "--", "-.", ":", "-", "--", "-.", ":"]

plt.figure(figsize=(12, 6))

for i in range(pesos.shape[1]):
    plt.plot(
        range(len(pesos)),
        pesos[:, i],
        marker=marcadores[i % len(marcadores)],
        linestyle=estilos[i % len(estilos)],
        markersize=4,
        linewidth=1.5,
        label=nomes_pesos[i],
    )

plt.xlabel("Época")
plt.ylabel("Valor do peso")
plt.title("Evolução dos pesos durante o treinamento")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
