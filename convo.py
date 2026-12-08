import numpy as np, sys
np.random.seed(1)
from keras.datasets import mnist
import os
import json

(x_train, y_train), (x_test, y_test) = mnist.load_data()

images, labels = (x_train[0:1000].reshape(1000, 28 * 28) / 255, y_train[0:1000])


# f = open("convo_images.json", "w")
# f.write(json.dumps(images.tolist(), indent = 4))
# f.close()

# np.savetxt("image.csv", images, delimiter=",", fmt="%d")
# os._exit(0)


one_hot_labels = np.zeros((len(labels), 10))
for i, l in enumerate(labels):
    one_hot_labels[i][l] = 1
labels = one_hot_labels

# print(labels.shape)

# f = open("labels.json", "w")
# f.write(json.dumps(labels.tolist(), indent = 4))
# f.close()
# os._exit(0)



test_images = x_test.reshape(len(x_test), 28 * 28) / 255
test_labels = np.zeros((len(y_test), 10))
for i, l in enumerate(y_test):
    test_labels[i][l] = 1


def tanh(x):
    return np.tanh(x)


def tanh2deriv(output):
    return 1 - (output ** 2)


def softmax(x):
    temp = np.exp(x)
    return temp / np.sum(temp, axis=1, keepdims=True)


alpha, iterations = (2, 300)
pixels_per_image, num_labels = (784, 10)
batch_size = 128

input_rows = 28
input_cols = 28
kernel_rows = 3
kernel_cols = 3
num_kernels = 16

hidden_size = ((input_rows - kernel_rows) * (input_cols - kernel_cols)) * num_kernels

# print("hidden size")
# print(hidden_size)
# os._exit(0)

# It has been flattened.

kernels = 0.02 * np.random.random((kernel_rows * kernel_cols, num_kernels)) - 0.01
weights_1_2 = 0.2 * np.random.random((hidden_size, num_labels)) - 0.1

# print("kernels")
# print(kernels)
# os._exit(0)

# f = open("convo_kernels.json", "w")
# f.write(json.dumps(kernels.tolist(), indent = 4))
# f.close()
# np.savetxt("convo_kernels.csv", kernels, delimiter=",", fmt="%.6f")


# np.savetxt("convo_weights_1_2.csv", weights_1_2, delimiter=",", fmt="%.6f")

# f = open("convo_weights_1_2.json", "w")
# f.write(json.dumps(weights_1_2.tolist(), indent = 4))
# f.close()
# os._exit(0)


# print("weights_1_2")
# print(weights_1_2)
# os._exit(0)


# Such kind of complicated codes are part of DSA
# that's why it is important.
def get_image_section(layer, row_from, row_to, col_from, col_to):
    section = layer[:, row_from:row_to, col_from:col_to]
    print(section.shape)
    print(section.reshape(-1, 1, row_to - row_from, col_to - col_from).shape)
    return section.reshape(-1, 1, row_to - row_from, col_to - col_from)

def save_layer_0(layer):
    f = open("convo_layer_0.json", "w")
    f.write(json.dumps(layer.tolist(), indent = 4))
    f.close()

for j in range(iterations):
    correct_cnt = 0
    
    # print(int(len(images)))
    # print(int(batch_size))
    # print(int(len(images) / batch_size))
    # os._exit(0)
    
    
    # This should make 7 iterations.
    # This happens 7 times so that we could cover all the images
    # in 7 iterations.
    for i in range(int(len(images) / batch_size)):
        batch_start, batch_end = ((i * batch_size), ((i + 1) * batch_size))
        
        # 0-128
        # son on ...
        layer_0 = images[batch_start:batch_end]
        # print(layer_0)
        layer_0 = layer_0.reshape(layer_0.shape[0], 28, 28)
        # print(layer_0.shape)
        # print(layer_0[1].shape)
        # np.savetxt("layer_0_shape.csv", layer_0, delimiter=",", fmt="%d")
        save_layer_0(layer_0[1])
        os._exit(0)
        
        # Now that we got the layer_0 in shape
        # we can place windows over it.
        sects = list()
        # print(layer_0.shape[1])
        # os._exit(0)
        # 28-3+1 = 25
        for row_start in range(layer_0.shape[1] - kernel_rows + 1):
            for col_start in range(layer_0.shape[2] - kernel_cols + 1):
                # print(row_start)
                # print(col_start)
                # os._exit(0)
                # Now this will give me image section as a patch.
                sect = get_image_section(
                    layer_0,
                    row_start,
                    row_start + kernel_rows,
                    col_start,
                    col_start + kernel_cols
                )
                
                # print(sect) [[[[]]]]
                sects.append(sect)
                
        # print(len(sects))
        # os._exit(0)

        # because of axis=1, it only concatenating second axis.
        # that's why concatinating all (128,1,3,3) gives (128,676,3,3)
        expanded_input = np.concatenate(sects, axis=1)
        # [[]]
        # print(expanded_input.shape)
        # os._exit(0)
        es = expanded_input.shape
        flattened_input = expanded_input.reshape(es[0] * es[1], -1)
        print("flattened_input")
        print(flattened_input.shape)
        os._exit(0)
        kernel_output = flattened_input.dot(kernels)
        layer_1 = tanh(kernel_output.reshape(es[0], -1))
        
        # (128, 10000)
        # print(layer_1 .shape)
        
        # print(layer_1)

        dropout_mask = np.random.randint(2, size=layer_1.shape)
        layer_1 *= dropout_mask * 2
        layer_2 = softmax(np.dot(layer_1, weights_1_2))

        for k in range(batch_size):
            labelset = labels[batch_start + k:batch_start + k + 1]
            _inc = int(np.argmax(layer_2[k:k + 1]) == np.argmax(labelset))
            correct_cnt += _inc

        layer_2_delta = (labels[batch_start:batch_end] - layer_2) / (batch_size * layer_2.shape[0])
        layer_1_delta = layer_2_delta.dot(weights_1_2.T) * tanh2deriv(layer_1)
        layer_1_delta *= dropout_mask

        weights_1_2 += alpha * layer_1.T.dot(layer_2_delta)
        l1d_reshape = layer_1_delta.reshape(kernel_output.shape)
        k_update = flattened_input.T.dot(l1d_reshape)
        kernels -= alpha * k_update

    test_correct_cnt = 0
    for i in range(len(test_images)):
        layer_0 = test_images[i:i + 1]
        layer_0 = layer_0.reshape(layer_0.shape[0], 28, 28)
        layer_0.shape

        sects = list()
        for row_start in range(layer_0.shape[1] - kernel_rows):
            for col_start in range(layer_0.shape[2] - kernel_cols):
                sect = get_image_section(
                    layer_0,
                    row_start,
                    row_start + kernel_rows,
                    col_start,
                    col_start + kernel_cols
                )
                sects.append(sect)

        expanded_input = np.concatenate(sects, axis=1)
        es = expanded_input.shape
        flattened_input = expanded_input.reshape(es[0] * es[1], -1)
        kernel_output = flattened_input.dot(kernels)
        layer_1 = tanh(kernel_output.reshape(es[0], -1))
        
        
        layer_2 = np.dot(layer_1, weights_1_2)
        # print(layer_2.shape)
        test_correct_cnt += int(np.argmax(layer_2) == np.argmax(test_labels[i:i + 1]))

    if (j % 1 == 0):
        sys.stdout.write(
            "\n" +
            "I:" + str(j) +
            " Test-Acc:" + str(test_correct_cnt / float(len(test_images))) +
            " Train-Acc:" + str(correct_cnt / float(len(images)))
        )
