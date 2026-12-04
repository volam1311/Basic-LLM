# Introduction

Chat models take a prompt and return text. Used as a finished service, that exchange is a black box: when the reply is nonsense, or when a product needs a specific behavior, there is little to inspect.

This course opens that box one stage at a time. Modules 1 to 4 follow the forward pass, from text to one next-word distribution. Module 5 adds the loss and one weight update. Where a number needs checking, the lesson includes a short NumPy snippet.

```mermaid
flowchart LR
  text[Text to numbers] --> predict[Next-word probabilities]
  predict --> attention[Attention]
  attention --> stack[Transformer block]
  stack --> train[Loss and one update]
```

1. **Text to numbers.** Split the text into tokens and turn each token into a vector.
2. **Predicting the next word.** Turn the last vector into a probability for every word in the vocabulary.
3. **Attention.** Let every token look at the other tokens, so a prediction can depend on earlier words.
4. **The transformer.** Stack that idea into a stable block, then generate text one token at a time.
5. **Training.** Compare that distribution with the true next token and take one step that changes the weights.

The design comes from [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The paper map points each section of the paper back at the lesson that covers it.

Next: [What an LLM does](<Fundamentals/What an LLM Does.md>)
