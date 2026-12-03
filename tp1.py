import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from huffmancodec import *
from utils import *

# Acceleration, Cylinders, Displacement, Horsepower, ModelYear, Weight, MPG
NAMES = ["Acceleration", "Cylinders", "Displacement", "Horsepower", "ModelYear", "Weight", "MPG"]
# coluna -> tamanho do agrupamento: Displacement, Horsepower, Weight
BINNING = {2: 5, 3: 5, 5: 40}

def ex1(excel, prints=False):
    data = pd.read_excel(excel)
    matrix = data.values
    if prints:
        print(matrix)
    names=data.columns.values.tolist()
    if prints:
        print(names)
    return matrix, names

def ex2(matrix, names):
    # Representar graficamente os valores das variáveis MPG, Acceleration, Cylinders, Displacement, Horsepower e Weight,

    fig, axs = plt.subplots(3, 2)
    for i in range(0,6):
        axs[i//2,i%2].scatter(matrix[:,i],matrix[:,6],c='purple')
        axs[i//2,i%2].set_title(names[i]+" vs "+names[6])
        axs[i//2,i%2].set_xlabel(names[i])
        axs[i//2,i%2].set_ylabel(names[6])
    fig.tight_layout()
    plt.show()

def ex3(matrix, prints=False):
    # Converte matriz e alfabeto para uint16

    matrix = matrix.astype(np.uint16)
    if prints:
        print(matrix)
    alphabet = np.zeros(65536, dtype=np.uint16)
    return alphabet, matrix


def ex4(matrix, prints=False):
    # Para cada valor da matriz, incrementar o valor no alfabeto

    freq = np.zeros(7, dtype=np.ndarray)
    for i in range(0,7):
        freq[i] = frequency(matrix[:,i],65536)
    if prints:
        print(freq)
    return freq

def ex5(names, values):
    # Implementar uma função que permita representar um gráfico de barras mediante o resultado obtido no ponto anterior
    # O resultado para cada variável, deve ser apresentado em figuras individuais
    # Representar no gráfico somente elementos do alfabeto com número de ocorrências não nulo

    for i in range(0,7):
        plot_values(names[i], values[:,i])

def ex6(values):
    # Fazer agrupamento de símbolos (binning) para as variáveis Weight, Displacement e Horsepower.
    # Na fonte, símbolos dentro de um intervalo predefinido, deverão assumir todos o mesmo valor.
    # A escolha do símbolo mais representativo para cada intervalo, e que irá substituir todos os
    # elementos do intervalo, deverá ser aquele com maior número de ocorrências.
    # Para a variável Weight, deve considerar o agrupamento de 40 símbolos consecutivos, começando pelo primeiro
    # elemento do alfabeto. Este parâmetro deverá ser inserido como variável de entrada da função.
    # Para as variáveis Displacement e Horsepower deverá considerar um agrupamento de 5 símbolos
    # consecutivos, começando pelo primeiro elemento do alfabeto
    # Uma vez feita a substituição, deverá repetir os pontos 4 e 5, para estas três variáveis.
    # Acceleration	Cylinders	Displacement	Horsepower	ModelYear	Weight	MPG

    binned = values.copy()
    for column, window in BINNING.items():
        binned[:,column] = binning(values[:,column], window)

    for column in BINNING:
        plot_values(NAMES[column], binned[:,column])
    return binned

def ex7(val):
    return entropy(val)

def ex8(val):
    freq = frequency(val,65536)
    prob = freq[freq > 0] / val.size
    codec = HuffmanCodec.from_data(val)
    _, lengths = codec.get_code_len()
    media = np.sum(prob * lengths)
    var = np.sum(prob * np.power(lengths - media, 2))
    return media, var

def ex9(names, matrix):
    # Calcular os coeficientes de correlação de Pearson entre a variável MPG e as restantes variáveis.
    # Utilize a função corrcoef do Numpy.

    for i in range(0,7):
        print(f"Correlação entre MPG e {names[i]}:", np.corrcoef(matrix[:,6],matrix[:,i])[0,1])

def ex10(names, matrix):
    # Implemente uma função que permita o cálculo da informação mútua (MI) entre a variável MPG e as restantes variáveis.
    # Weight, Displacement e Horsepower entram agrupadas (ex6)

    mpg = matrix[:,6]
    info = []
    for i in range(0,6):
        x = binning(matrix[:,i], BINNING[i]) if i in BINNING else matrix[:,i]
        info.append(entropy(x) + entropy(mpg) - min_join_entropy(x, mpg))
        print(f"Informação mútua entre MPG e {names[i]}:", info[-1])
    return info

def predict(matrix, skip=None):
    # 𝑀𝑃𝐺𝑝𝑟𝑒𝑑 =−5.5241−0.146∗𝐴𝑐𝑐𝑒𝑙𝑒𝑟𝑎𝑡𝑖𝑜𝑛−0.4909∗𝐶𝑦𝑙𝑖𝑛𝑑𝑒𝑟𝑠
    # +0.0026∗𝐷𝑖𝑠𝑡𝑎𝑛𝑐𝑒−0.0045∗𝐻𝑜𝑟𝑠𝑒𝑝𝑜𝑤𝑒𝑟+0.6725
    # ∗𝑀𝑜𝑑𝑒𝑙−0.0059∗𝑊𝑒𝑖𝑔ℎ𝑡
    coefficients = np.array([-0.146, -0.4909, 0.0026, -0.0045, 0.6725, -0.0059])
    if skip is not None:
        coefficients[skip] = 0
    return -5.5241 + matrix[:,:6] @ coefficients

def ex11(names, matrix, info):
    # Os valores de MPG podem ser estimados em função das restantes variáveis,
    # utilizando uma relação (simples). Comparar com o MPG real, com todos os
    # termos, sem o de menor MI e sem o de maior MI
    real = matrix[:,6].astype(float)
    low, high = int(np.argmin(info)), int(np.argmax(info))
    for label, skip in (("Todos os termos", None), (f"Sem {names[low]} (menor MI)", low),
                        (f"Sem {names[high]} (maior MI)", high)):
        pred = predict(matrix, skip)
        print(f"{label}: erro absoluto medio {np.mean(np.abs(pred - real)):.2f} MPG")
        print("    real:    ", real[:8])
        print("    estimado:", np.round(pred[:8], 1))

def main():
    print("\n---EX1---")
    matrix, names = ex1("CarDataset.xlsx")

    print("---EX2---")
    ex2(matrix, names)

    print("---EX3---")
    _, matrix = ex3(matrix)

    print("---EX4---")
    ex4(matrix)

    print("---EX5---")
    ex5(names, matrix)

    print("---EX6---")
    binned = ex6(matrix)

    print("---EX7---")
    for i in range(0,7):
        print(f"Valor medio teorico {names[i]}: {ex7(matrix[:,i]):.4f}")
    for i in BINNING:
        print(f"Valor medio teorico {names[i]} (agrupada): {ex7(binned[:,i]):.4f}")
    print(f"Valor medio teorico do dataset: {ex7(matrix):.4f}")

    print("---EX8---")
    for label, data in (("", matrix), (" (agrupada)", binned)):
        for i in range(0,7) if not label else BINNING:
            media, var = ex8(data[:,i])
            print(f"{names[i]}{label}: media {media:.4f} bits, variancia {var:.4f}")
    media, var = ex8(matrix.flatten())
    print(f"Dataset: media {media:.4f} bits, variancia {var:.4f}")

    print("---EX9---")
    ex9(names, matrix)

    print("---EX10---")
    info = ex10(names, matrix)

    print("---EX11---")
    ex11(names, matrix, info)

if __name__ == "__main__":
    main()
