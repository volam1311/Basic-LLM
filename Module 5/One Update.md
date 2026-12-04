# One update

A gradient step changes the weights in the direction that reduces the loss. With learning rate `lr`:

```text
W = W - lr * gradient_of_W
```

Use the last-token predictor. The last token's vector is `x = [1, 0, 0, 0]`, so `logits = x @ W` is the first row of `W`. Start that row at the familiar scores `[2, 1, 0, -1, -2]`, and take the true token to be `mat`.

The logit gradient from the previous lesson is `p - one_hot(mat)`. Because `x` is a one-hot vector, the gradient of `W` is an outer product: that logit gradient written into the first row, and zeros elsewhere.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

x = np.array([1.0, 0.0, 0.0, 0.0])
W = np.zeros((4, 5))
W[0] = [2.0, 1.0, 0.0, -1.0, -2.0]
target = 0
lr = 0.5

probs = softmax(x @ W)
logit_grad = probs.copy()
logit_grad[target] -= 1.0
W_next = W - lr * np.outer(x, logit_grad)

print(np.round(x @ W_next, 4))
# [ 2.1818  0.8829 -0.0431 -1.0158 -2.0058]
print(np.round(softmax(x @ W_next), 4))
# [0.6959 0.1899 0.0752 0.0284 0.0106]
print(round(-np.log(probs[0]), 4), round(-np.log(softmax(x @ W_next)[0]), 4))
# 0.4519 0.3625
```

`mat`'s logit rises from 2 to about 2.182, and its probability rises from about 0.636 to about 0.696. The loss falls from about 0.452 to about 0.363. One step. A real training run repeats this on billions of tokens. The learning rate decides how large each step is. `0.5` is large on purpose so the change is visible. A trained model uses a much smaller rate.

Next: [Teacher forcing](<Teacher Forcing.md>)
