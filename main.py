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
    return np.exp(Z) / np.sum(np.exp(Z), axis=0) # exp = e^x

def forward_pass(W1, b1, W2, b2, X): 
    Z1 = W1.dot(X) + b1 
    A1 = ReLU(Z1)
    Z2 = W1.dot(A1) + b2 
    A2 = softmax(Z2) 

def one_hot(Y): 
    one_hot_Y = np.zeros(((Y.size, Y.max() + 1))) # 10 output classes
    oen_hot_Y[np.arange(Y.size), Y] = 1 # specify which row should be 1 
    one_hot_Y = one_hot_Y.T
    return one_hot_Y 

def deriv_ReLU(Z): 
    return Z > 0  # Derivative of a y=x line is one 

def back_prop(Z1, Z2, W2, b2 Y, A1, A2): 
    m = Y.size() 
    one_hot_Y = one_hot(Y) 
    dZ2 = A2 - one_hot(Y) 
    dW2 = 1/ m * dZ2.dot(A1.T) 
    db2 = 1 / m * np.sum(dZ2, 2) 
    dZ1 = W2.T.dot(dZ2) * 
    dW1 = 1 / m * dZ1.dot(X, T) 
    db1 = 1 / m * np.sum(dZ1, 2) 
    return dW1, db1, dW2, db2

def = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha): 
    W1 = W1 - alpha * dW1 
    b1 = b1 - alpha*db1 
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2

def get_accuracy(predictions, Y):
    print(predictions, Y) 
    return np.sum(predictions == Y) / Y.size() 

def get_predictions(A2): 
    return np.argmax(A2, 0) 

def grandient_descent(X, Y, iterations, alpha): 
    W1, b1, W2, b2 = init_params() 
    for i in range(iterations): 
        Z1, A1, Z2, A2 = forward_pass(W1, b1, W2, b2, X) 
        dW1, db1, dW2, db2 = back_prop(Z1, Z2, W2, b2, Y, A1, A2) 
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha) 
        if (i % 10 == 0): 
            print("Iteration: ", i) 
            print("Accuracy: ", get_accuracy(get_predictions(A2), Y))

    return W1, b1, W2, b2

W1, b1, W2, b2 = gradient_descent(X_train, Y_train, iterations=1000, alpha=0.01)
