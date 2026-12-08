import numpy as np
import os

# -----------------------------
# 1️⃣ Initialize example data
# -----------------------------
batch_size = 4            # for simplicity
image_size = 28
kernel_size = 3
num_kernels = 16          # number of filters
output_neurons = 10       # final dense layer output

# Random "images" (batch_size, 28,28)
layer_0 = np.random.rand(batch_size, image_size, image_size)

# print(layer_0.shape)
# os._exit(0)

# Random filters / kernels (flattened: 3*3 → 9)
kernels = np.random.randn(kernel_size * kernel_size, num_kernels)

# (9,16)
# print(kernels.shape)
# os._exit(0)

# Dense layer weights (layer_1 → layer_2)
# We'll figure out layer_1 size after convolution
weights_1_2 = None  # to be defined later

# -----------------------------
# 2️⃣ Extract 3x3 patches and flatten
# -----------------------------
patches = []

for row_start in range(image_size - kernel_size + 1):
    for col_start in range(image_size - kernel_size + 1):
        # Take 3x3 patch for all images in batch
        patch = layer_0[:, row_start:row_start+kernel_size, col_start:col_start+kernel_size]
        # shape = (batch_size, 3, 3)
        patch = patch.reshape(batch_size, -1)  # flatten to (batch_size, 9)
        # print(patch)
        # np.savetxt("patches.csv", np.array(patch), delimiter=",", fmt="%.6f")
        # os._exit(0)
        patches.append(patch)
        
# list
# print(len(patches))
# print(patches)
mypatches = np.array(patches)
# print(mypatches.shape)
# np.savetxt("patches.csv", mypatches, delimiter=",", fmt="%.6f")
# os._exit(0)


# Combine all patches: shape = (batch_size * num_patches, 9)
flattened_input = np.concatenate(patches, axis=0)
print("Flattened input shape:", flattened_input.shape)

# -----------------------------
# 3️⃣ Apply kernels via dot product
# -----------------------------
# shape: (batch_size*num_patches, 9) ⋅ (9, num_kernels) → (batch_size*num_patches, num_kernels)
kernel_output = flattened_input.dot(kernels)
print("Kernel output shape:", kernel_output.shape)

# Optional: apply activation (e.g., ReLU)
layer_1 = np.maximum(kernel_output, 0)
print("Layer_1 shape:", layer_1.shape)

# -----------------------------
# 4️⃣ Flatten layer_1 for dense layer
# -----------------------------
# layer_1 already 2D: (batch_size*num_patches, num_kernels)
if weights_1_2 is None:
    weights_1_2 = np.random.randn(layer_1.shape[1], output_neurons)

# Compute final dense layer output
layer_2 = layer_1.dot(weights_1_2)
print("Layer_2 shape:", layer_2.shape)

# -----------------------------
# 5️⃣ Saving intermediate data
# -----------------------------
# -----------------------------
# 5️⃣ Save all intermediate arrays as CSV
# -----------------------------
# 5a. layer_0 (flatten images row-wise)
np.savetxt("layer_0.csv", layer_0.reshape(batch_size, -1), delimiter=",", fmt="%.6f")

# 5b. flattened_input
np.savetxt("flattened_input.csv", flattened_input, delimiter=",", fmt="%.6f")

# 5c. kernel_output
np.savetxt("kernel_output.csv", kernel_output, delimiter=",", fmt="%.6f")

# 5d. layer_1
np.savetxt("layer_1.csv", layer_1, delimiter=",", fmt="%.6f")

# 5e. layer_2
np.savetxt("layer_2.csv", layer_2, delimiter=",", fmt="%.6f")

# Optional: kernels and weights
np.savetxt("kernels.csv", kernels, delimiter=",", fmt="%.6f")
np.savetxt("weights_1_2.csv", weights_1_2, delimiter=",", fmt="%.6f")

print("All intermediate arrays saved as CSV!")
