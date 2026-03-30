# Machine Learning — A Beginner's Guide

## What is Machine Learning?

Machine learning (ML) is a branch of artificial intelligence where systems learn from data instead of being explicitly programmed. Instead of writing rules by hand, you give a model examples and it figures out the patterns on its own.

There are three main types of machine learning:

**Supervised Learning** — You provide labeled examples (input + correct output). The model learns to map inputs to outputs. Examples: spam detection, image classification, house price prediction.

**Unsupervised Learning** — You provide unlabeled data and let the model find hidden structure. Examples: customer segmentation, anomaly detection, topic modeling.

**Reinforcement Learning** — An agent learns by trial and error, receiving rewards or penalties for actions. Examples: game-playing AI, robotics, recommendation systems.

## How Neural Networks Work

A neural network is a stack of layers, each containing many neurons. Data flows forward through the network (forward pass), and errors flow backward during training (backpropagation).

Each neuron computes a weighted sum of its inputs, adds a bias, and applies an activation function. Common activation functions:
- ReLU (Rectified Linear Unit): max(0, x) — simple and fast
- Sigmoid: outputs between 0 and 1 — useful for binary classification
- Softmax: outputs sum to 1 — useful for multi-class classification

## The Training Loop

Training a neural network follows this cycle:
1. Feed a batch of data through the network (forward pass)
2. Compute the loss (how wrong the prediction is)
3. Calculate gradients with backpropagation
4. Update weights using an optimizer (like Adam or SGD)
5. Repeat thousands of times

## Overfitting and Underfitting

Overfitting happens when a model memorizes training data and fails to generalize. Signs: high training accuracy, low validation accuracy.

Underfitting happens when a model is too simple to learn the patterns. Signs: low accuracy on both training and validation data.

Solutions for overfitting:
- Dropout: randomly deactivate neurons during training
- Regularization (L1/L2): penalize large weights
- More training data
- Early stopping: halt training when validation loss stops improving

## Large Language Models (LLMs)

LLMs like GPT-4 and Gemini are neural networks trained on vast amounts of text. They use the Transformer architecture, which relies on a mechanism called attention.

Attention allows the model to focus on relevant parts of the input when generating each word. When you type "The bank by the river was steep," the model uses attention to understand that "bank" refers to a riverbank, not a financial bank.

Training an LLM involves predicting the next token in a sequence across billions of examples. This simple objective, applied at scale, results in models that can write, reason, code, and converse.

## Key Terms Glossary

- **Parameter**: A learnable weight in the model. GPT-4 has ~1.7 trillion.
- **Token**: A chunk of text (word, subword, or character) the model processes.
- **Embedding**: A vector representation of a token or sentence.
- **Fine-tuning**: Further training a pre-trained model on a specific task.
- **Inference**: Using a trained model to make predictions (no training happening).
- **Batch size**: Number of examples processed simultaneously during training.
- **Learning rate**: How big a step the optimizer takes when updating weights.
- **Epoch**: One full pass through the training dataset.