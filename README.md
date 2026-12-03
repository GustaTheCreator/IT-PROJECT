# Information theory: car dataset analysis

Entropy, Huffman coding, binning, correlation and mutual information applied to a car dataset, to see which variables best predict fuel consumption (MPG). Coursework for Information Theory (Teoria da Informação), practical assignment 1. The assignment (in Portuguese) is [TP1_2023.pdf](TP1_2023.pdf).

## Run

```bash
pip install -r requirements.txt
python tp1.py
```

It prints the results of each exercise and opens the plots one by one; close a window to continue. Set `MPLBACKEND=Agg` to run without windows.

## Test

```bash
python test_tp1.py
```

It checks that the entropy is a lower bound for the Huffman code length (and less than one bit below it) and that mutual information is never negative.

## Files

| File | Contents |
| --- | --- |
| `tp1.py` | One function per exercise (`ex1` to `ex11`) |
| `utils.py` | Occurrence counting, entropy, joint entropy, binning, bar plots |
| `huffmancodec.py` | Huffman codec provided by the course |
| `CarDataset.xlsx` | Data |

## Notes

- As the assignment asks, values are converted to `uint16`, so decimals are truncated.
- Weight is binned in groups of 40 symbols; Displacement and Horsepower in groups of 5. Each group is replaced by its most frequent symbol.
