# The loss

Modules 1 to 4 stop at a probability for every vocabulary word. Training needs one more number: how far that distribution is from the true next token. That number is the loss.

The logits are the same five scores as in [Logits and softmax](<../Module 2/Logits and Softmax.md>): `[2, 1, 0, -1, -2]` for `mat`, `floor`, `table`, `banana`, `hat`. Softmax turns them into probabilities. Cross-entropy then reads only the probability of the true token:

```text
loss = -log(p_true)
```

```mermaid
flowchart LR
  logits[Logits] --> probs[Softmax]
  probs --> nll["loss = -log of the true token"]
```

A confident correct guess has a probability near 1, and `-log` of that is near 0. A tiny probability makes a large loss.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
words = ["mat", "floor", "table", "banana", "hat"]
logits = np.array([2.0, 1.0, 0.0, -1.0, -2.0])

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

probs = softmax(logits)

def loss(target):
    return -np.log(probs[target])

print(np.round(probs, 4))
print("mat", round(loss(0), 4))        # 0.4519
print("banana", round(loss(3), 4))     # 3.4519
```

If the true next word is `mat`, its probability is about 0.636 and the loss is about 0.452. If the true next word is `banana`, its probability is about 0.032 and the loss is about 3.452. The same distribution is a good prediction in the first case and a bad one in the second. The loss is what says which.

Next: [Gradients](Gradients.md)
