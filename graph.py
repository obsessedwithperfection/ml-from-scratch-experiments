import numpy as np
import matplotlib.pyplot as plt
import json

# -----------------------------
# Load training history (your JSON data)
# -----------------------------
with open("data.json", "r") as f:
    history = json.load(f)

weights = history["weights"]
errors = history["errors"]

# -----------------------------
# Your problem setup
# -----------------------------
x = 100      # <-- this matches your training input
y = 0.8      # <-- target value

# Error function
def error(w):
    prediction = w * x
    return (prediction - y) ** 2

# -----------------------------
# Sweep a wide range of weights for true quadratic curve
# -----------------------------
# Sweep a very wide range of weights to capture full bowl
w_curve = np.linspace(-5, 5, 500)   # instead of using min(weights), max(weights)
e_curve = [error(w) for w in w_curve]

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8,6))


# Full quadratic curve
plt.plot(w_curve, e_curve, label="Full Quadratic Curve", color="blue")

# Your gradient descent path
plt.plot(weights, errors, "ro-", label="Training Path")

# True optimum
optimal_w = y/x
plt.scatter([optimal_w], [error(optimal_w)], color="green", s=80, zorder=5, label="Optimal Weight")



plt.xlabel("Weight")
plt.ylabel("Error")
plt.title("Error vs Weight")
plt.legend()
plt.grid(True)
plt.show()
