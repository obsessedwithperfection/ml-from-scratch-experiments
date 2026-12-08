import numpy as np
import json

# Initialize parameters as 2D arrays
weight = np.array([
    [0.5]
    ])   # shape (1,1)

bias   = np.array([
    [0.5]
])   # shape (1,1)


# row * column
# 5   * 1

# Data
inputs = np.array([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [4.0],
])   # shape (5,1)

goal_pred = np.array([
    [27.0], 
    [29.0],
    [30.4],
    [30.9],
    [32.1]
])  # shape (5,1)

alpha = 0.01  # learning rate


data = []

weights = []
biases = []
errors = []


# This program is simply folowing 

for iteration in range(4000):
    # Forward pass (keep everything 2D)
    pred = np.matmul(inputs,weight) + bias  # (5,1)

    # Error
    error = np.mean((pred - goal_pred) ** 2)  # scalar

    # Gradients
    w_derivative = inputs.T.dot(pred - goal_pred)  # (1,1)
    b_derivative = np.sum(pred - goal_pred, keepdims=True)  # (1,1)

    # Update weights and bias
    weight -= alpha * w_derivative
    bias   -= alpha * b_derivative

    # Store for tracking
    
    track = {
        "weight" : weight.tolist(),
        "bias" : bias.tolist(),
        "error" : error.tolist(),
    }
    
    data.append(track)
    

    # Logging
    if iteration % 500 == 0:
        print(f"Iteration {iteration}")
        print(f"Weight: {weight[0,0]:.6f}")
        print(f"Bias: {bias[0,0]:.6f}")
        print(f"Error: {error:.10f}")
        print(f"Prediction:\n{pred.T}")
        print("=" * 50)
       
       
 
        
# data = {
#     "weights" : weights,
#     "biases" : biases,
#     "errors" : errors
# }

f = open("linear_regression.json", "w")
f.write(json.dumps(data, indent = 4))
f.close()

