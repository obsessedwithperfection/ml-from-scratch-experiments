import numpy as np
import os
np.random.seed(1)


alpha = 0.2
hidden_size = 4
streetlights = np.array( [
[ 1, 0, 1 ],
[ 0, 1, 1 ],
[ 0, 0, 1 ],
[ 1, 1, 1 ] ] )

walk_vs_stop = np.array([[ 1, 1, 0, 0]]).T

# hidden_weights = [
#     [w11, w12, w13, w14]
#     [w21, w22, w23, w24]
#     [w31, w32, w33, w34]
# ]

# These same weights will be used for each row of streetlight input.

# output_weights = [
#     [v1]
#     [v2]
#     [v3]
#     [v4]
# ]


weights_0_1 = 2*np.random.random((3,hidden_size)) - 1
# print(weights_0_1)

weights_1_2 = 2*np.random.random((hidden_size,1)) - 1
# print(weights_1_2)

# os._exit(0)



# layer_0 = streetlights[0]
# print(layer_0)

# layer_1 = relu(np.dot(layer_0,weights_0_1))
# # I need to know how relu function is working here.
# print(layer_1)
# # The result is [-0.          0.51828245 -0.         -0.        ]
# # so it actually converted negative numbers to 0. I know it is -0 but it does not matter
# # either is positive or negative 0. 0 is 0. 


# layer_2 = np.dot(layer_1,weights_1_2)

# # layer_2 is actually the final prediction.

for iteration in range(60):
# for iteration in range(1):
    layer_2_error = 0
    for i in range(len(streetlights)):
        layer_0 = streetlights[i:i+1]
        layer_1 = np.dot(layer_0,weights_0_1)
        # print(np.dot(layer_0,weights_0_1))
        # print(layer_1)
        layer_2 = np.dot(layer_1,weights_1_2)
        
        # print("layer_1")
        # print(layer_0)
        # print(weights_1_2.T)
        # print((walk_vs_stop[i:i+1] - layer_2).dot(weights_1_2.T))
        # print(relu2deriv(layer_1))

        layer_2_error += np.sum((layer_2 - walk_vs_stop[i:i+1]) ** 2)
        layer_1_delta= (walk_vs_stop[i:i+1] - layer_2).dot(weights_1_2.T)
        # print("layer_1_delta")
        # print((walk_vs_stop[i:i+1] - layer_2).dot(weights_1_2.T))
        # print(layer_1)
        # print(layer_1_delta)
        layer_2_derivative = layer_1.T.dot(walk_vs_stop[i:i+1] - layer_2)
        # print(layer_2_derivative)
        # print("*" * 50)
        # print(layer_0.T)
        # print(layer_1_delta)
        layer_1_derivative = layer_0.T.dot(layer_1_delta)
        # print(layer_1_derivative)
        weights_1_2 = weights_1_2 + (alpha * layer_2_derivative)
        weights_0_1 = weights_0_1 + (alpha * layer_1_derivative) 
    #     break
    # break
    if(iteration % 10 == 9):
        print("Error:" + str(layer_2_error))



for i in range(4):
    layer_0 = streetlights[i : i+1]
    layer_1 = np.dot(layer_0,weights_0_1)
    layer_2 = np.dot(layer_1,weights_1_2)


    print(layer_2)






