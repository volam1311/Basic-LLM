# Teacher forcing

A training sequence holds several next-token questions at once. For `the big cat sat` the true pairs are `the → big`, `big → cat`, and `cat → sat`. Each input is the true token from the data. The model is not first asked to guess, then fed its own guess. That choice is teacher forcing.

```mermaid
flowchart LR
  the[the] --> big[big]
  big --> cat[cat]
  cat --> sat[sat]
```

The loss for the sequence is the average of the per-token losses. The weights below prefer the true next word with logit 2 and give the other three words logit 0.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
words = ["the", "big", "cat", "sat"]
# Row i is the logits for the word that follows words[i].
W = np.array([
    [0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0],
    [0.0, 0.0, 0.0, 2.0],
])
tokens = [0, 1, 2, 3]

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

losses = []
for i in range(len(tokens) - 1):
    probs = softmax(W[tokens[i]])
    losses.append(-np.log(probs[tokens[i + 1]]))
    print(words[tokens[i]], "->", words[tokens[i + 1]], round(losses[-1], 4))

print("mean", round(float(np.mean(losses)), 4))  # 0.3408
```

Each step has loss about 0.341, so the sequence loss is about 0.341. The same average on an untrained matrix of zeros, where every probability is 0.25, is `-log(0.25)`, about 1.386. The update from the previous lesson is then applied to this average, not to a single token.

In a transformer the three positions are one forward pass. The causal mask from [the context-aware predictor](<../Module 3/Context-Aware Predictor.md>) keeps each position from reading future tokens. The targets are still the true next tokens.

Next: [Inference](Inference.md)
