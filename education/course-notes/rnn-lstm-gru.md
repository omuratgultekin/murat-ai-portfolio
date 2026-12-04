# RNN, LSTM and GRU | Sequence Modelling

These notes summarize sequence models covered in my Walsh College DBA in AI and Machine Learning. The example is classifying a customer support message as positive or negative. Word tokens or embeddings form the sequence, and the final hidden state feeds a classifier.

## Why a sequence model?

A feedforward network treats each input as a fixed collection of values. A recurrent network processes one time step at a time and passes a hidden state forward. Later steps can use a representation of earlier context. In a basic RNN, gradients can become very small or very large during backpropagation through many steps, making long range dependencies hard to learn.

## The three models

| Model | Main idea | What to consider |
| --- | --- | --- |
| Vanilla RNN | Reuses the same hidden state update at each time step. | Compact starting point. Long sequences can be difficult to train because gradients pass through many recurrent steps. |
| LSTM | Adds a cell state and input, forget and output gates. | Gates regulate what enters, remains in or leaves the cell state. More parameters and computation than a basic recurrent layer. |
| GRU | Uses reset and update gates with a hidden state. | A gated alternative with no separate cell state. Compare it when model size and training speed matter. |

Common LSTM equations are

$$i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i),\quad f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f),\quad o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)$$

$$c_t=f_t\odot c_{t-1}+i_t\odot\tanh(W_c x_t+U_c h_{t-1}+b_c),\quad h_t=o_t\odot\tanh(c_t)$$

The cell state carries information forward. The forget gate regulates what remains, while the input and output gates control updates and the exposed hidden state. Gate behavior is learned from data. It does not guarantee that the network has discovered a human interpretable rule.

## Example in PyTorch

With batch_first=True, input shape is batch × sequence length × features. Packing prevents the recurrent layer from treating padding after each message as real words. Use a validation set for selection and a separate held out test set for the final comparison.

~~~python
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class MessageClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, kind="lstm"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.sequence = layer(embedding_dim, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, state = self.sequence(packed)
        hidden = state[0] if isinstance(state, tuple) else state
        return self.classifier(hidden[-1])

model = MessageClassifier(vocab_size=12000, embedding_dim=128, hidden_size=96, kind="gru")
tokens = torch.randint(1, 12000, (4, 20))
lengths = torch.tensor([20, 17, 12, 8])
logits = model(tokens, lengths)
print(logits.shape)  # four examples, two class scores each
~~~

In a complete training loop, pass logits and integer labels to CrossEntropyLoss. Do not apply softmax before that loss. Convert class scores into probabilities at inference only if the interface needs them.

## A fair comparison

Use the same training and validation split, vocabulary, embeddings, sequence length limit, optimizer, batch size and stopping rule for all three models. Track macro F1, per class recall, parameter count, training time and inference time. Accuracy alone can hide poor performance on an underrepresented class. Repeat each run with a few random seeds and report the mean and spread.

## Self check

1. What extra state does an LSTM carry compared with a GRU?
2. Why does packing a padded batch help sequence training?
3. If the LSTM has higher accuracy but takes twice as long, what else do you need before choosing it?
4. Why should the final test split stay separate from model selection?

<details>
<summary>Suggested answers</summary>

1. An LSTM carries hidden state and cell state. A GRU carries hidden state only.
2. Packing skips padded positions so they do not act as extra sequence tokens.
3. Compare per class recall and macro F1, parameter and runtime cost, variability across seeds, and latency requirements.
4. Repeatedly selecting settings against test results makes the final score optimistic. Tune on train and validation, then evaluate the chosen setup on the holdout.

</details>

## References

- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)
