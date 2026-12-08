import json
import numpy as np
import time

weight = np.array([0.5])   # slope m
bias   = np.array([0.5])  # intercept b

inputs = np.array([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [4.0],
])

goal_pred = np.array([27.0, 29.0, 30.4, 30.9, 32.1])
alpha = 0.01  # learning rate

weights = []
biases = []
errors = []

for iteration in range(4000):
    total_error = 0
    total_w_derivative = 0
    total_b_derivative = 0
    
    # Compute total error and total gradient for all points
    for i in range(len(goal_pred)):
        pred = inputs[i].dot(weight) + bias
        error = (pred - goal_pred[i]) ** 2
        total_error += error

        # gradients
        w_derivative = (pred - goal_pred[i]) * inputs[i]
        b_derivative = (pred - goal_pred[i]) * 1.0  # derivative wrt bias

        total_w_derivative += w_derivative
        total_b_derivative += b_derivative

    # Update weights and bias (batch update)
    weight = weight - alpha * total_w_derivative
    bias   = bias   - alpha * total_b_derivative

    # Store for tracking
    weights.append(weight.copy())
    biases.append(bias.copy())
    errors.append(total_error)
    
    
    print("M Delta:" + str(total_w_derivative))
    print("Weight:" + str(weight))
    print("Bias:" + str(bias))
    print(f"Error: {error[0]:.10f}")
    print("Prediction:" + str(pred))
    print("=" * 50)
    # time.sleep(10)
    

