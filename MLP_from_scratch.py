import numpy as np
import matplotlib.pyplot as plt

#Below is code for fitting an input of evenly spaced values to a sin curve. 

#define activation function
def ReLU(x):
    '''
    common activation function used as it is mostly linear
    except for x<0, this small amount of non-linearity ensures
    our output won't be a straight (linear) line yet it is still
    very easy to compute and to find the derivative for.
    '''
    #basically f(x)=x except f(x)=0 when x<0, introducing non linearity
    x[x<=0] = 0
    return x

#derivative of activation function
def ReLU_deriv(x):
    #essentially a step function, 0 for x<0 then jumps to 1 as soon as x>0
    x[x<=0] = 0
    x[x>0] = 1
    return x

#set learning rate
a = 0.001

#defining input and target output
x = np.arange(0,5,0.01)
y_pred = np.sin(x)

# 5/0.01 = 500, keeping length of input and bias vectors the same for simplicity
# weights(w) are matrices of shape (500,500) again for simplicity,
# I will send a diagram explaining why weights need to be in matrix form 
N = 500

#initialise weights and biases
#(needs to be very small to get an output in range of target)
#I've chosen 3 'layers' but you can have as many as required.
w1 = 0.000000001 * np.ones((N,N))
w2 = w1
w3 = w1

b1 = 0.000000001 * np.ones(N)
b2 = b1
b3 = b1

for i in range(0,801):
    '''
    We have to introduce what's called an activation function (ReLU),
    to break linearity. Without it, no matter how many layers we add,
    the output will always be a linear combination of the input. (i.e linear regression)
    '''
    #forward pass
    f = np.matmul(w1,x)+b1
    g = np.matmul(w2,ReLU(f))+b2
    y = np.matmul(w3,ReLU(g))+b3

    #backprop
    '''
    We are using the mean squared error loss function here,
    L = sum(y - y_pred)^2
    We find the partial derivatives to update weights and biases using gradient descent
    so that this loss can be as small as we can possibly make it.
    '''
    dL_db3 = 2*(y-y_pred) #L = sum(y-y_pred)^2
    dL_dw3 = dL_db3 * ReLU(g)
    dL_db2 = dL_db3 * np.matmul(w3,ReLU_deriv(g))
    dL_dw2 = dL_db2 * ReLU(f)
    dL_db1 = dL_db2 * np.matmul(w2,ReLU_deriv(f))
    dL_dw1 = dL_db1 * x

    #update weights and biases for next forward pass
    '''
    Gradient descent step, we move weights and biases in the direction
    of the negative gradient scaled by the learning rate "a" as this is
    the direction the minimum will be in.
    '''
    w1 -= a*dL_dw1
    b1 -= a*dL_db1
    w2 -= a*dL_dw2
    b2 -= a*dL_db2
    w3 -= a*dL_dw3
    b3 -= a*dL_db3

    #plots the output every 20 epochs (cycles)
    #just to show how the neural net 'learns'
    if i % 20 == 0:
        plt.plot(x,y,label='output')
        plt.plot(x,y_pred,label='target')
        plt.legend()
        plt.show()