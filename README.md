# Neural Networks From Scratch (JavaScript)

This repository contains several small neural networks implemented **from scratch in JavaScript**, without using any machine learning libraries.

The goal of the project is to understand how neural networks work internally:

- forward propagation
- backpropagation
- gradient descent
- activation functions
- weight updates

Everything is implemented manually using plain JavaScript.

---

# Implemented Examples

## 1. Addition Network

A small neural network that learns to **add two numbers**.

Goal:

```a + b → output```


This example demonstrates:

- regression
- continuous output
- training with gradient descent

---

## 2. XOR Network

A classic neural network example.

Goal:

```
0 XOR 0 → 0
0 XOR 1 → 1
1 XOR 0 → 1
1 XOR 1 → 0
```


This example demonstrates:

- why a **single-layer perceptron cannot solve XOR**
- why **hidden layers are necessary**

---

## 3. XOR with ReLU

Same XOR problem but using **ReLU activation** instead of sigmoid in hidden layers.

This example demonstrates:

- the effect of different activation functions
- why ReLU often trains faster than sigmoid

---

## 4. Line Detection in a 3×3 Matrix

A neural network that detects whether a **horizontal line of 1s exists** in a 3×3 binary matrix.


This example demonstrates:

- multi-layer neural networks
- simple pattern recognition
- training on a full input space

---

# Neural Network Features

The networks in this repository implement:

- forward propagation
- backpropagation
- gradient descent
- sigmoid activation
- ReLU activation
- manual weight initialization
- bias neurons

No external libraries are used.

---


Each example contains:

- network implementation
- training loop
- generated training data (when needed)

---

# Why This Repository Exists

Most machine learning tutorials hide the important parts inside frameworks like:

- TensorFlow
- PyTorch
- Keras

This project focuses on **understanding the mechanics behind neural networks** by implementing everything manually.

---

# Future Ideas

Possible extensions:

- visualize learned weights
- add loss functions (MSE / cross entropy)
- implement mini-batch training
- experiment with deeper networks
- implement simple convolution filters

---
