# I will make my own data to consume
# no more social media.
import random
import os
import time
import numpy as np



# f(x) = x , where x > 0
# f(x) = 0 , where x < 0
def relu(x):
    return (x > 0) * x

# f'(x) = 1 , where x > 0
# f'(x) = 0 , where x < 0
def relu2deriv(output):
    return output>0

# # def getNumber(a):
# #     b = random.randint(1, 10)
# #     if (b > a):
# #         return b
# #     else:
# #         b = getNumber(a)
# #         return b


if __name__ == "__main__":
    
    while True:
        os.system("clear")
        arr = np.random.uniform(-1, 1, 3)  # values between -1 and 1

        print(arr)
        print("")

        print("f(x) = x , where x > 0")
        print("f(x) = 0 , where x < 0")
        print(relu(arr))
        print("")
        print("f'(x) = 1 , where x > 0")
        print("f'(x) = 0 , where x < 0")
        print(relu2deriv(relu(arr)))
        
        # time.sleep(5)
        input()
        
