import numpy as np
import os
import json
import time
np.random.seed(1)

def relu(x):
    return (x > 0) * x

def relu2deriv(output):
    return output>0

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

layers = []
layer_2_derivatives = []
layer_1_derivatives = []
weights_0_1s = []

for iteration in range(60):
# for iteration in range(1):
    layer_2_error = 0
    for i in range(len(streetlights)):
        
    # This need to be recorded.
    # all three layers at the same time
        layer_0 = streetlights[i:i+1]
        without_relu_layer_1 = np.dot(layer_0,weights_0_1)
        layer_1 = relu(without_relu_layer_1)
        layer_2 = np.dot(layer_1,weights_1_2)
        
        
        layers.append({
            "layer_0" : layer_0.tolist(),
            "weights_0_1" : weights_0_1.tolist(),
            "layer_1" : without_relu_layer_1 .tolist(),
            "relu_layer_1" : layer_1.tolist(),
            "weights_1_2" :weights_1_2.tolist(),
            "layer_2" : layer_2.tolist(),
        })
        
        # print(layer_1)
        # print(weights_1_2)

        layer_2_error += np.sum((layer_2 - walk_vs_stop[i:i+1]) ** 2)
        
        
        without_relu_layer_1_delta= (walk_vs_stop[i:i+1] - layer_2).dot(weights_1_2.T)
        layer_1_delta= without_relu_layer_1_delta*relu2deriv(layer_1)
          # This need to be recorded
        layer_1_derivative = layer_0.T.dot(layer_1_delta)
        
   
        layer_1_derivatives.append(  {
            "layer_0" : layer_0.T.tolist(),
            # "dot" : "dot",
            "walk_vs_stop" : walk_vs_stop[i:i+1].tolist(),
            "layer_2" : layer_2.tolist(),
            "(walk_vs_stop[i:i+1] - layer_2)" : (walk_vs_stop[i:i+1] - layer_2).tolist(),
            "weights_1_2" : weights_1_2.T.tolist(),
            "layer_1" : layer_1.tolist(),
            "relu2deriv_layer_1" : relu2deriv(layer_1).tolist(),
            "layer_1_delta" : without_relu_layer_1_delta .tolist(),
            "relu_layer_1_delta" : layer_1_delta.tolist(),
            "layer_1_derivative" : layer_1_derivative.tolist(),
        })
        
       
        # print("layer_1_delta")
        # print(layer_1_delta)
        
        # While recording this data, I need to be carefull about
        # the relu function too because my main purpose of recording
        # the data was to test the activation functions like relu.
        
        # This need to be recorded
        layer_2_derivative = layer_1.T.dot(walk_vs_stop[i:i+1] - layer_2)
        
        
        # I think for delta calculation, I should create
        # another table.
        
        layer_2_derivatives.append(  {
            "layer_1" : layer_1.T.tolist(),
            "walk_vs_stop" : walk_vs_stop[i:i+1].tolist(),
            "layer_2" : layer_2.tolist(),
            "(walk_vs_stop[i:i+1] - layer_2)" : (walk_vs_stop[i:i+1] - layer_2).tolist(),
            "layer_2_derivative" : layer_2_derivative.tolist(),
        })
        
      
        
     
        # This should be recorded too
        weights_1_2 = weights_1_2 + (alpha * layer_2_derivative)
        # This should be recorded too
        
        
        
        before_weights_0_1 = weights_0_1
        weights_0_1 = weights_0_1 + (alpha * layer_1_derivative) 
        weights_0_1s .append(  {
            "before_weights_0_1" : before_weights_0_1.tolist(),
            "alpha" : alpha,
            "layer_1_derivative" : layer_1_derivative .tolist(),
            "(alpha * layer_1_derivative)" : (alpha * layer_2_derivative) .tolist(),
            "weights_0_1" : weights_0_1.tolist(),
        })
        
        
    
    if(iteration % 10 == 9):
        print("Error:" + str(layer_2_error))



# for i in range(4):
#     layer_0 = streetlights[i:i+1]
#     layer_1 = relu(np.dot(layer_0,weights_0_1))
#     layer_2 = np.dot(layer_1,weights_1_2)


#     print(layer_2)

f = open("layers.json", "w")
f.write(json.dumps(layers, indent = 4))
f.close()

f = open("layer_1_derivatives.json", "w")
f.write(json.dumps(layer_1_derivatives, indent = 4))
f.close()


f = open("layer_2_derivatives.json", "w")
f.write(json.dumps(layer_2_derivatives, indent = 4))
f.close()

f = open("weights_0_1s.json", "w")
f.write(json.dumps(weights_0_1s, indent = 4))
f.close()





