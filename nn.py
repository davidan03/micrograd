import random
from value import Value

class Module:
    """
    General building block for MLPs.
    """
    def zero_grad(self):
        """
        Resets the gradients of the neural network to avoid accumulating
        gradients after every step in optimization.
        """
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []

class Neuron(Module):
    def __init__(self, num_inputs):
        """
        Initializes a Neuron with a list of weights that corresponds
        to the number of inputs and a bias (the innate trigger happiness
        of this Neuron)
        
        :param num_inputs: number of inputs to this Neuron
        """
        self.w = [Value(random.uniform(-1, 1)) for _ in range(num_inputs)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x): # allows Neuron to be called like function n(x)
        """
        Sums up wi * xi pairwise and then adds the bias of this Neuron.
        Returns the output of this Neuron after tanh activation.
        
        :param x: a list of input data for this Neuron, matching in size with
                  num_inputs
        """

        pre_activation = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        activation = pre_activation.tanh()

        return activation
    
    def parameters(self):
        """
        Returns the parameters of this Neuron as a list.
        """
        return self.w + [self.b]
    
class Layer(Module):
    def __init__(self, num_inputs, num_outputs):
        """
        Initializes a Layer with num_outputs Neurons, and each Neuron
        having num_inputs inputs.
        
        :param num_inputs: number of inputs per Neuron in this Layer
        :param num_outputs: the number of Neurons in this Layer
        """
        self.neurons = [Neuron(num_inputs) for _ in range(num_outputs)]

    def __call__(self, x):
        """
        Returns a list of outputs of each Neuron in this Layer.
        
        :param x: a list of input data for each Neuron in self.neurons,
                  matching in size with num_inputs
        """
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self):
        """
        Returns the parameters of every Neuron in this Layer as a list.
        """
        return [p for neuron in self.neurons for p in neuron.parameters()]
    
class MLP(Module):
    def __init__(self, num_inputs, num_outputs):
        """
        Initializes an MLP with num_inputs features, and num_outputs
        corresponding to the number of Neurons per Layer.
        
        :param num_inputs: number of input features to this MLP
        :param num_outputs: a list specifying number of Neurons per layer,
                            e.g. [4, 4, 1] (4 neurons, 4 neurons, 1 neuron)
        """
        # If num_inputs is 3 and num_outputs is [4, 4, 1], size is [3, 4, 4, 1]
        size = [num_inputs] + num_outputs

        # Ensures that each Layer's output size matches the next Layer's input size
        self.layers = [Layer(size[i], size[i + 1]) for i in range(len(num_outputs))]

    def __call__(self, x):
        """
        Returns the output of this MLP for the list of input features.
        
        :param x: list of input features to this MLP
        """
        # Each Layer's output becomes the next's input
        for layer in self.layers:
            x = layer(x)

        return x
    
    def parameters(self):
        """
        Returns every parameter in this MLP as a list.
        """
        return [p for layer in self.layers for p in layer.parameters()]