import numpy as np
import pandas as pd
from preprocess import load_and_preprocess

HIDDEN = 128  # 10 hidden neurons caused dead ReLUs (all pre-activations ~-51 at init)

def init_params():
    # He init: scale by sqrt(2/fan_in) to keep variance stable through ReLU layers
    W1 = np.random.randn(HIDDEN, 784) * np.sqrt(2 / 784)
    b1 = np.zeros((HIDDEN, 1))
    W2 = np.random.randn(10, HIDDEN) * np.sqrt(2 / HIDDEN)
    b2 = np.zeros((10, 1))
    return W1, b1, W2, b2

def ReLU(Z):
    return np.maximum(0, Z)

def softmax(Z):
    # Subtract max per column for numerical stability (prevents exp overflow)
    Z_stable = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z_stable)
    return exp_Z / np.sum(exp_Z, axis=0)

def forward_pass(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2  # Fixed: was W1
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2  # Fixed: was missing return

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1  # Fixed: typo oen_hot_Y
    one_hot_Y = one_hot_Y.T
    return one_hot_Y

def deriv_ReLU(Z):
    return Z > 0

def back_prop(Z1, A1, A2, W2, X, Y):  # Fixed: signature (removed unused b2/Z2, added X)
    m = Y.size  # Fixed: .size() -> .size (numpy property, not method)
    one_hot_Y = one_hot(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * dZ2.dot(A1.T)
    db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)  # Fixed: axis=2 -> axis=1
    dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1)              # Fixed: was incomplete expression
    dW1 = 1 / m * dZ1.dot(X.T)                        # Fixed: X, T -> X.T
    db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)  # Fixed: axis=2 -> axis=1
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):  # Fixed: def = -> def
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2

def get_predictions(A2):
    return np.argmax(A2, 0)

def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size  # Fixed: Y.size() -> Y.size

def gradient_descent(X, Y, iterations, alpha):  # Fixed: grandient -> gradient
    W1, b1, W2, b2 = init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_pass(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = back_prop(Z1, A1, A2, W2, X, Y)  # Fixed: call matches new signature
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        if i % 10 == 0:
            print(f"Iteration {i:4d} | Accuracy: {get_accuracy(get_predictions(A2), Y):.4f}")
    return W1, b1, W2, b2


X_train, Y_train, X_test, Y_test = load_and_preprocess()
X_train = X_train.T  # (784, 60000) — network expects features as rows
X_test  = X_test.T   # (784, 10000)

# alpha bumped from 0.01 to 0.1: 0.01 converges far too slowly in 1000 iterations
W1, b1, W2, b2 = gradient_descent(X_train, Y_train, iterations=1000, alpha=0.1)

print(f"\nFinal test accuracy: {get_accuracy(get_predictions(forward_pass(W1, b1, W2, b2, X_test)[3]), Y_test):.4f}")
