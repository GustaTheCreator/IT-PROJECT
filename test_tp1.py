# Run with: python test_tp1.py
import numpy as np
import tp1
from utils import binning, entropy, min_join_entropy

assert entropy(np.array([1, 2, 3, 4], dtype=np.uint16)) == 2
# intervals are ranges of the alphabet, not of positions in the data
values = np.array([81, 3, 42, 3, 44, 42, 42], dtype=np.uint16)
assert binning(values, 40).tolist() == [81, 3, 42, 3, 42, 42, 42]

matrix, names = tp1.ex1("CarDataset.xlsx")
assert names == tp1.NAMES
_, matrix = tp1.ex3(matrix)

for column in list(matrix.T) + [matrix.flatten()]:
    h = entropy(column)
    mean, _ = tp1.ex8(column)
    assert h - 1e-9 <= mean < h + 1, (h, mean)

info = tp1.ex10(names, matrix)
assert all(i >= 0 for i in info)
mpg = matrix[:, 6]
assert np.isclose(entropy(mpg) + entropy(mpg) - min_join_entropy(mpg, mpg), entropy(mpg))
print("OK")
