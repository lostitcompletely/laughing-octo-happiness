Fitiing to a sin(x) curve by passing x through an MLP in numpy.

/figs stores the current prediction from the model every 50 epochs,
in the code it plots every 20.

There are 3 layers (1 input 1 hidden and 1 output) and all the derivatives
are computed by hand for backpropagation, (np.grad can be used to make life easier).

ReLU activation function used for hidden layer
