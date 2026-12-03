import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def min_join_entropy(val1, val2):
    size = len(val1)
    if size == 0:
        size = 1
    joint_prob = {}

    for i in range(size):
        pair = (val1[i], val2[i])
        if pair in joint_prob:
            joint_prob[pair] += 1
        else:
            joint_prob[pair] = 1

    joint_entropy = 0
    for count in joint_prob.values():
        prob = count / size
        joint_entropy += - prob * np.log2(prob)

    return joint_entropy

def frequency(val, alphabet):
    freq = np.zeros(alphabet, dtype=np.uint16)
    for i in np.nditer(val):
        freq[i] += 1
    return freq

def entropy(values):
    # Limite teorico: numero medio de bits por simbolo
    _, counts = np.unique(values, return_counts=True)
    prob = counts / counts.sum()
    return -np.sum(prob * np.log2(prob))

def binning(values, window):
    # Para cada intervalo de simbolos do alfabeto ([0, window[, [window, 2*window[, ...),
    # substituir todos os valores desse intervalo pelo simbolo mais frequente

    freq = frequency(values,65536)
    new_values = values.copy()

    for start in np.unique(values // window) * window:
        most_freq = start + np.argmax(freq[start:start+window])
        new_values[(values >= start) & (values < start + window)] = most_freq
    return new_values

def plot_values(title, values):
    plt.xlabel(title)
    plt.ylabel("Count")
    freq = frequency(values,65536)
    symbols = np.nonzero(freq)[0]
    plt.bar(symbols, freq[symbols], color='red')
    plt.show()
