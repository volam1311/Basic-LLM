# Inference

Inference is the forward pass with the weights left where training put them. There is no true next token, so there is no loss and no gradient step. The choice rules from [Generation](<../Module 4/Generation.md>) turn the distribution into the token that gets appended.

```mermaid
flowchart TD
  forward[Forward pass]
  forward --> trainPath[Loss against the true next token]
  trainPath --> backward[Gradient step]
  backward --> newW[Updated weights]
  forward --> inferPath[Choose a token and append it]
  inferPath --> sameW[Same weights]
```

The two functions below share a forward pass. Only the training step writes a new `W`.

```python
import numpy as np

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

def training_step(W, x, target, lr=0.5):
    probs = softmax(x @ W)
    grad = probs.copy()
    grad[target] -= 1.0
    return W - lr * np.outer(x, grad)

def infer(W, x):
    return softmax(x @ W)

x = np.array([1.0, 0.0, 0.0, 0.0])
W = np.zeros((4, 5))
W[0] = [2.0, 1.0, 0.0, -1.0, -2.0]

updated = training_step(W, x, target=0)
probs = infer(W, x)
print(np.allclose(W[0], [2.0, 1.0, 0.0, -1.0, -2.0]))  # True
print(round(float(probs[0]), 4))                        # 0.6364
print(np.allclose(updated, W))                           # False
```

After `infer`, the first row of `W` is still `[2, 1, 0, -1, -2]` and `mat` still has probability about 0.636. `training_step` returns a different matrix.

One practical detail of a long generation: the keys and values of tokens already in the prefix do not change when a new token is appended. A cache stores them, with one vector per past token, per layer, per head. The next forward pass computes queries, keys, and values for the new token and reuses the rest. The weights stay the ones training produced.
