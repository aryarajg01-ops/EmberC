# EmberC

How much of a language model can I build in plain C? This experiment starts with next-byte prediction, a single attention head and handwritten backpropagation. The entire model fits in 14,656 floating-point parameters.

## Run it

With Make and a C11 compiler installed, run these commands from the project directory.

```sh
make test
make demo
```

The demo trains on 14 lines of original verse and generates 140 bytes. Here are the first four lines from a local run with the prompt `the moon rises over the `.

```text
the moon rises over the sleeping hills.
the sun fades over the silent sea.
the wind rolls over the silent sea.
the wind rolls over the sile t sea.
```

The first line reproduces a familiar ending in a new context. By line four, the model has split a word. The sample corpus is tiny enough to memorize, so fluent lines alone say little about generalization.

## Train on your own text

```sh
make ember
./ember train notes.txt 50000
./ember sample "Once upon a time" 300 0.8
```

Training replaces `ember.bin` in the current directory. Use plain text between 17 bytes and 4 MiB. ASCII works best because sampling individual bytes can break UTF-8 characters. Sampling takes a prompt, output length in bytes and temperature. Lower temperatures favor likely continuations. The random seed is fixed for repeatable experiments on the same build. Checkpoints use the native binary layout and are intended for the same build.

## Inside one training step

1. Pick a random 16-byte window and use the following byte as the target.
2. Add learned token and position embeddings, each 24 values wide.
3. Compare the last position's query with all 16 keys. Apply softmax to the scaled scores and mix the values.
4. Add the last embedding, apply tanh and predict a distribution over bytes seen in the corpus.
5. Differentiate cross-entropy by hand and update the weights with stochastic gradient descent.

Only the last position makes a prediction, so the attention window contains no future bytes. The test program checks a derivative from each parameter group numerically and verifies that one update reduces loss on a fixed example.

## First experiment

On Apple Silicon with Clang, the mean training loss fell from 2.3996 nats per byte in the first 1,000 updates to 0.1963 in the last 1,000 of 30,000. These measurements cover training data only.

This is a small model for studying LLM building blocks. It has no instruction tuning or chat interface. The next experiment is to hold out entire lines and compare attention with a model that sees only the last byte.
