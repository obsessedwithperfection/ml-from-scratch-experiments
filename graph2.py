import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import json

# Load your data
with open("data.json", "r") as f:
    data = json.load(f)

weights = np.array(data["weights"])
errors = np.array(data["errors"])

# Fit quadratic for visualization
fit = np.polyfit(weights, errors, 2)
quad = np.poly1d(fit)
w_range = np.linspace(min(weights)-0.5, max(weights)+0.5, 400)
e_range = quad(w_range)

# Numerical slope (derivative) at each point
slopes = np.gradient(errors, weights)

# Setup figure
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(w_range, e_range, label="Error Curve", color="blue")
line, = ax.plot([], [], 'ro-', lw=2, label="Gradient Descent Path")
point, = ax.plot([], [], 'go', markersize=10, label="Current Weight")
slope_line, = ax.plot([], [], 'k--', lw=2, label="Tangent (Slope)")
arrow = ax.arrow(0,0,0,0, color="red", head_width=0.05)  # placeholder arrow
ax.set_xlabel("Weight")
ax.set_ylabel("Error")
ax.set_title("Gradient Descent Animation with Tangent Slopes")
ax.legend()
ax.grid(True)

# Init function
def init():
    line.set_data([], [])
    point.set_data([], [])
    slope_line.set_data([], [])
    return line, point, slope_line, arrow

# Update function
def update(i):
    global arrow
    # Path + point
    line.set_data(weights[:i+1], errors[:i+1])
    point.set_data([weights[i]], [errors[i]])

    # Remove old arrow
    arrow.remove()

    # Draw tangent line (slope) at current point
    slope = slopes[i]
    w0, e0 = weights[i], errors[i]

    # make the tangent line longer
    w_line = np.linspace(w0-0.8, w0+0.8, 50)
    e_line = slope * (w_line - w0) + e0
    slope_line.set_data(w_line, e_line)

    # Add arrow showing slope direction (downhill)
    step = 0.3
    arrow = ax.arrow(w0, e0, step, slope*step,
                     color="red", head_width=0.05, length_includes_head=True)

    return line, point, slope_line, arrow

# Animate
ani = animation.FuncAnimation(
    fig, update, frames=len(weights),
    init_func=init, blit=False, interval=700, repeat=False
)

plt.show()
