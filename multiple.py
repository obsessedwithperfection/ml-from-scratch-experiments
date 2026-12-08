def w_sum(a, b):
    assert(len(a) == len(b))
    output = 0
    for i in range(len(a)):
        output += (a[i] * b[i])
    return output

def neural_network(inputs, weights):
    pred = w_sum(inputs, weights)
    return pred


inputs = [1, 2, 3]
weights = [0.2, 0.4, 0.6]
print(neural_network(inputs, weights))