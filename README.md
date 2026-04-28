# Neural Network from Scratch

A fully hand-rolled neural network trained on MNIST — no PyTorch, no TensorFlow, just **NumPy** and **math**.

Inspired by [this video](https://www.youtube.com/watch?v=w8yWXqWQYmU&list=PLfzcn6Jp0f8shspGroxT4amLYR_hIV1ji) by Samson Zhang.

---

## What it does

Classifies handwritten digits (0–9) from the MNIST dataset by implementing every piece of the training loop by hand:

- Forward pass
- Backpropagation
- Gradient descent weight updates

Reaches **~94% test accuracy** in 1000 iterations.

---

## Architecture

```
Input (784)  →  Hidden (128, ReLU)  →  Output (10, Softmax)
```

| Layer  | Shape      | Activation |
|--------|------------|------------|
| Input  | 784        | —          |
| Hidden | 128 units  | ReLU       |
| Output | 10 units   | Softmax    |

**Loss:** Cross-entropy (implicit in the softmax + one-hot backprop derivation)  
**Optimizer:** Vanilla gradient descent (`α = 0.1`)  
**Weight init:** He initialization (`sqrt(2 / fan_in)`) to prevent dead ReLUs

---

## Math

### Forward pass

$$Z^{[1]} = W^{[1]} X + b^{[1]}$$
$$A^{[1]} = \text{ReLU}(Z^{[1]})$$
$$Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$$
$$A^{[2]} = \text{softmax}(Z^{[2]})$$

### Backpropagation

$$dZ^{[2]} = A^{[2]} - Y_{\text{one-hot}}$$
$$dW^{[2]} = \frac{1}{m} \, dZ^{[2]} (A^{[1]})^T$$
$$dZ^{[1]} = (W^{[2]})^T dZ^{[2]} \odot \mathbf{1}[Z^{[1]} > 0]$$
$$dW^{[1]} = \frac{1}{m} \, dZ^{[1]} X^T$$

### Weight update

$$W \leftarrow W - \alpha \, dW \qquad b \leftarrow b - \alpha \, db$$

---

## Project structure

```
.
├── preprocess.py   # Reads raw IDX binary files, normalises pixels to [0, 1]
├── main.py         # Network definition, training loop, accuracy reporting
├── archive/        # Raw MNIST IDX binary files (not committed)
└── data/           # Preprocessed CSVs written by preprocess.py (not committed)
```

---

## Getting started

```bash
# 1. Clone
git clone https://github.com/virkvarjun/numpy_neural_network-.git
cd numpy_neural_network-

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install numpy pandas

# 4. Add the MNIST dataset
#    Download from https://yann.lecun.com/exdb/mnist/ and place the four
#    .idx3-ubyte / .idx1-ubyte files inside an archive/ folder.

# 5. Train
python main.py
```

Sample output:

```
Iteration    0 | Accuracy: 0.0894
Iteration   10 | Accuracy: 0.6723
Iteration  100 | Accuracy: 0.8802
Iteration  500 | Accuracy: 0.9235
Iteration  990 | Accuracy: 0.9404

Final test accuracy: 0.9401
```

---

## Dependencies

| Package | Purpose                        |
|---------|--------------------------------|
| numpy   | All tensor math and training   |
| pandas  | Reading/writing preprocessed CSVs |

No deep learning frameworks used anywhere.
