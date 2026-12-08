import numpy as np, sys
import os

f = open('reviews.txt')
raw_reviews = f.readlines()
f.close()


f = open('labels.txt')
raw_labels = f.readlines()
f.close()


tokens = list(map(lambda x: set(x.split(" ")), raw_reviews))


# these tokens are the list of objects represented as sentences and each object contains the words
# words in comma format.
# print(tokens)
# os._exit(0)


vocab = set()
for sent in tokens:
    # print(sent)
    for word in sent:
        if len(word) > 0:
            vocab.add(word)

vocab = list(vocab)

# print(vocab)
# os._exit(0)

word2index = {}
for i, word in enumerate(vocab):
    word2index[word] = i
    
# Every word will get the index here.
# print(word2index)
# os._exit(0)

input_dataset = list()
for sent in tokens:
    sent_indices = list()
    for word in sent:
        try:
            sent_indices.append(word2index[word])
        except:
            ""
    input_dataset.append(list(set(sent_indices)))
    
# print(input_dataset)

target_dataset = list()
for label in raw_labels:
    if label == 'positive\n':
        target_dataset.append(1)
    else:
        target_dataset.append(0)
        
# print(target_dataset)
        
        
import numpy as np

np.random.seed(1)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# alpha, iterations = (0.01, 2)
alpha, iterations = (0.01, 1)
hidden_size = 100


weights_0_1 = 0.2 * np.random.random((len(vocab), hidden_size)) - 0.1

# print(weights_0_1.shape)
# os._exit(0)


weights_1_2 = 0.2 * np.random.random((hidden_size, 1)) - 0.1

correct, total = (0, 0)


for iter in range(iterations):
    for i in range(len(input_dataset) - 1000):
        x, y = (input_dataset[i], target_dataset[i])
        # print(len(x))
        # print(weights_0_1[x].shape)
        # print(len(np.sum(weights_0_1[x], axis=0)))
        # os._exit(0)
        layer_1 = sigmoid(np.sum(weights_0_1[x], axis=0))
        
        # print(layer_1)
        # os._exit(0)
        
        
        
        layer_2 = sigmoid(np.dot(layer_1, weights_1_2))
        layer_2_delta = layer_2 - y
        layer_1_delta = layer_2_delta.dot(weights_1_2.T)

        weights_0_1[x] =  weights_0_1[x] - layer_1_delta * alpha
        weights_1_2 =  weights_1_2 - np.outer(layer_1, layer_2_delta) * alpha

        if np.abs(layer_2_delta) < 0.5:
            correct += 1
        total += 1

        if i % 10 == 9:
            progress = str(i / float(len(input_dataset)))
            sys.stdout.write(
                '\rIter:' + str(iter)
                + ' Progress:' + progress[2:4]
                + '.' + progress[4:6]
                + '% Training Accuracy:'
                + str(correct / float(total)) + '%'
            )

    print()
    correct, total = (0, 0)


# So this is for testing only.
for i in range(len(input_dataset) - 1000, len(input_dataset)):
    x = input_dataset[i]
    y = target_dataset[i]
    layer_1 = sigmoid(np.sum(weights_0_1[x], axis=0))
    layer_2 = sigmoid(np.dot(layer_1, weights_1_2))
    if np.abs(layer_2 - y) < 0.5:
        correct += 1
    total += 1

print("Test Accuracy:" + str(correct / float(total)))
