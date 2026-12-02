import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Carregamento dos dados de validação
dados = pd.read_csv("dataset/prepared/dicas/validation_normal.csv")


# Calcula a saída do modelo a partir das entradas e dos pesos
def prever(X, w):
    return X @ w


# Preparação das entradas e da variável alvo
info = dados.select_dtypes(include=[np.number])
info = info.drop(columns=["a"], errors="ignore").to_numpy()

# Adição da coluna de bias
info = np.column_stack([info, np.ones(len(info))])

answr = np.array(dados["a"])


# Pesos obtidos durante o treinamento
w = [0.151, -0.234, -0.051, 0.006, -0.288, 0.183, 0.134, 0.167]


# Avaliação do modelo no conjunto de validação
erros = np.zeros(len(info))

for i in range(len(info)):
    erros[i] = answr[i] - prever(info[i], w)

# Cálculo do erro quadrático médio (MSE)
print(f"MSE: {np.mean(erros**2):.3f}")
