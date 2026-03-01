import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x): # Sigmoid activation function
    # f(x)  1 / (1 + e^(-x))
    return 1 / (1 + np.exp(-x))

def deriv_sigmoid(x):
    #Derivative of sigmoid function is f(x) * (1-f(x))

    fx = sigmoid(x)
    return fx * (1-fx)

def mse_loss(y_true, y_pred): # How far off the model is - takes in arrays
    return ((y_true - y_pred) ** 2).mean()

class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias




class NeuralNetwork:
    '''
    Network with
    - 2 Inputs
    - 1 hidden layer with 2 neurons (h1, h2)
    - 1 output layer with 1 neuron (o1) Predicts Gender Male = 0 Female = 1

    w = [0,1] for all
    b = 0 for all
    '''

    def __init__(self):
        # Weights & biases are initialized to random to begin with
        self.w1 = np.random.normal()
        self.w2 = np.random.normal()
        self.w3 = np.random.normal()
        self.w4 = np.random.normal()
        self.w5 = np.random.normal()
        self.w6 = np.random.normal()

        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()

    def feedforward(self, x):
        # x is an array with 2 elements
        h1 = sigmoid(self.w1 * x[0] + self.w2 * x[1] + self.b1) # Pounds * weighting for pounds + height * weighting for height + const bias
        h2 = sigmoid(self.w3 * x[0] + self.w4 * x[1] + self.b2) 
        o1 = sigmoid(self.w5 * h1 + self.w6 * h2 + self.b3)
        return o1


    def train(self, data, all_y_trues):
        '''
        - Data will be a n x 2 array, where n is the # of samples in dataset
            - array[n - 1][0] is weight nth person
            - array[n - 1][1] is height of nth person
        - all_y_trues is an n long array with the true values
        '''
        
        learn_rate = 5
        epochs = 1000 # times iterating through dataset


        # Plotting
        epochs_plot = []
        losses = []

        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                # Feedforward function for later
                sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
                h1 = sigmoid(sum_h1) # normalize it

                # Same thing for second neuron
                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = sigmoid(sum_h2) # normalize it

                sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
                o1 = sigmoid(sum_o1)
                y_pred = o1

                # Calculate partial derivatives
                # d_L_d_w1 is partial L / partial w1 or how L changes with a small change in w1
                d_L_d_ypred = -2 * (y_true - y_pred) # Derived from L = (1-y_pred)^2 from Mean Squared Error (aka mse_loss function)

                # o1
                d_ypred_d_w5 = h1 * deriv_sigmoid(sum_o1) 
                d_ypred_d_w6 = h2 * deriv_sigmoid(sum_o1) 
                d_ypred_d_b3 = deriv_sigmoid(sum_o1)

                d_ypred_d_h1 = self.w5 * deriv_sigmoid(sum_o1)
                d_ypred_d_h2 = self.w6 * deriv_sigmoid(sum_o1)

                '''
                Derived from: change in L over change in w5 ( or any weight w(n)) is equal 
                to how L changes as y pred changes times how y pred changes as w(n) changes. This comes from the chain rule

                Now we can rewrite how y pred changes as w(n) changes as how y pred changes as h(n) changes times how h(n) changes as w(n) changes.
                We can do this since w(n) (the weight) only effects one node h(n), so we can just focus on the affects of how those change together.

                This gives us a final result of how y pred changes as w5 changes is equal to: how L changes as ypred changes * how ypred
                changes as h1 changes * how h1 changes as w1 changes.

                we can rewrite how y pred changes as h1 changes equal to w1 * f(x), since that's the literal computation we're doing. However,
                since this is a derivative, we'll take the derivative of this side. w1 is a const, so it stays, and we derive f(x).
                
                f(x) = (1 + e^-x)^-1
                f'(x) = -1(1+ e^-x)^-2 * d/dx (1+e^-x)
                f'(x) = -1(1+e^-x)^-2 * (-e^-x)
                f'(x) = e^-x / (1+e^-x)^2
                simplify...
                f'(x) = 1 - f(x)

                therefore, how ypred changes as h1 changes = w5 * f'(w5h1 + w6h2 + b3)

                for the last term, how h1 changes as w1 changes, we get x1 * f'(w1x1 + w2x1 + b1)
                where x1 is weight and x2 is height. Again, this works for any h(n) and w(n) node or weight.

                '''

                # Neuron h1
                d_h1_d_w1 = x[0] * deriv_sigmoid(sum_h1)
                d_h1_d_w2 = x[1] * deriv_sigmoid(sum_h1)
                d_h1_d_b1 = deriv_sigmoid(sum_h1)

                # Neuron h2
                d_h2_d_w3 = x[0] * deriv_sigmoid(sum_h2)
                d_h2_d_w4 = x[1] * deriv_sigmoid(sum_h2)
                d_h2_d_b2 = deriv_sigmoid(sum_h2)

                #Updating Weights/biases

                #h1

                self.w1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w1 # chain rule!
                self.w2 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                self.b1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                # Neuron h2
                self.w3 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                self.w4 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.b2 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                # Neuron o1
                self.w5 -= learn_rate * d_L_d_ypred * d_ypred_d_w5
                self.w6 -= learn_rate * d_L_d_ypred * d_ypred_d_w6
                self.b3 -= learn_rate * d_L_d_ypred * d_ypred_d_b3
            if epoch % 10 == 0:
                y_preds = np.apply_along_axis(self.feedforward, 1, data)
                loss = mse_loss(all_y_trues, y_preds)
                print("Epoch %d loss: %.3f" % (epoch, loss))

                #updating plots
                epochs_plot.append(epoch)
                losses.append(loss)
                

        fig, ax = plt.subplots()
        ax.plot(epochs_plot, losses, linestyle='-', linewidth = 2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training loss')
        ax.grid(True)
        ax.autoscale_view
        line, = ax.plot([], [], marker='o', linestyle='-')  # empty line to update
        plt.show()





# Changeable Dataset
data = np.array([
    [-2, -1],  # Alice
    [25, 6],   # Bob
    [17, 4],   # Charlie
    [-15, -6], # Diana
])

all_y_trues = np.array([
  1, # Alice
  0, # Bob
  0, # Charlie
  1, # Diana
])

# Command to actually run network
network = NeuralNetwork()

network.train(data, all_y_trues)