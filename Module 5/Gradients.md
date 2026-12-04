# Gradients

The loss says how wrong the distribution is. A gradient says which way each logit should move to make that loss smaller.

For cross-entropy after softmax, the gradient with respect to the logits is the predicted distribution with 1 subtracted from the true token:

```text
gradient = p - one_hot(true token)
```

The true token's entry is negative, so a step that subtracts the gradient raises that logit. Every other entry is positive, so the same step lowers those logits.

A finite difference checks the first entry. Nudge the `mat` logit by a tiny `eps`, recompute the loss, and divide the change by `eps`.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
logits = np.array([2.0, 1.0, 0.0, -1.0, -2.0])

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

probs = softmax(logits)
target = 0  # mat
gradient = probs.copy()
gradient[target] -= 1.0
print(np.round(gradient, 4))
# [-0.3636  0.2341  0.0861  0.0317  0.0117]

eps = 1e-5
base = -np.log(softmax(logits)[target])
nudged = logits.copy()
nudged[0] += eps
slope = (-np.log(softmax(nudged)[target]) - base) / eps
print(round(slope, 4))        # -0.3636
print(round(gradient[0], 4))  # -0.3636
```

The two numbers agree. The rest of the backward pass applies this same idea at every weight: how the loss changes if that weight moves a little. The next lesson takes one step with this gradient.

Next: [One update](<One Update.md>)
