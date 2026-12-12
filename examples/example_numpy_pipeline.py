import numpy as np

from pyjiting import jit


@jit
def normalize(rows: np.ndarray, bias: np.ndarray) -> np.ndarray:
    shifted = rows + bias
    scale = np.sqrt(np.sum(shifted * shifted, axis=1, keepdims=True))
    return shifted / np.maximum(scale, 1e-12)


data = np.arange(12, dtype=np.float64).reshape(4, 3)
print(normalize(data, np.array([1., 0., -1.])))
