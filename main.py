import numpy as np 
import pandas as pd 

def init_params(): 
    W1 = np.random.randn(10, 784) - 0.5 # -0.5 to 0.5
    b1 = np.random.randn(10, 1) - 0.5
    W2 = np.random.randn(10, 10) - 0.5
    b2 = np.random.randn(10, 1) - 0.5
    return W1, b1, W2, b2

def ReLU(Z): 
    relu = np.maximum(0, Z) # element wise max
    return relu

def softmax(Z): 
    return exp(Z) / np.sum(exp(Z)) 

def forward_pass(W1, b1, W2, b2, X): 
    Z1 = W1.dot(X) + b1 
    A1 = ReLU(Z1)
    Z2 = W1.dot(A1) + b2 
    A2 = softmax(Z2) 
