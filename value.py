import math

class Value:
    """
    Stores a single scalar value and its gradient.
    """
    def __init__(self, data, _children=(), _op=''):
        self.data = data

        # The gradient is the derivative of the output
        # with respect to the current variable
        # Set to 0 automatically, so it can be computed through
        # backpropagation later
        self.grad = 0.0

        # Tells us the Value objects used to create this Value
        # Internal variables for DAG graphs
        self._prev = set(_children)
        self._op = _op

        # A function that determines how the output gradients will
        # help calculate this current gradient (backpropagation)
        # Starts as None because leaf node is the base case where
        # backpropagation doesn't occur
        self._backward = lambda: None

    def __repr__(self):
        """
        Returns a str representation of this Value object.
        """
        return f"Value(data={self.data})"
    
    def __add__(self, other):
        """
        Defines how to add two Value objects and stores an
        _backward function object.
        
        :param other: the other Value object to be added
        """
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.data + other.data, (self, other), '+')

        # Use chain rule with "local" derivatives & "global" derivatives
        # Check chain rule in Leibniz's notation if confused
        # Using addition causes the output gradient to "flow" to its
        # children's gradients
        def _backward():
            self.grad += 1.0 * output.grad
            other.grad += 1.0 * output.grad

        # Store function object using closure
        output._backward = _backward

        return output
    
    def __mul__(self, other):
        """
        Defines how to multiply two Value objects and stores an
        _backward function object.
        
        :param other: the other Value object to be multiplied
        """
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.data * other.data, (self, other), '*')

        # Use chain rule with "local" derivatives & "global" derivatives
        # Check chain rule in Leibniz's notation if confused
        def _backward():
            self.grad += other.data * output.grad
            other.grad += self.data * output.grad

        # Store function object using closure
        output._backward = _backward

        return output
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supports int/float powers"
        output = Value(self.data**other, (self, ), f'**{other}')

        def _backward():
            # Uses power rule for local derivative
            self.grad += other * self.data**(other - 1) * output.grad

        output._backward = _backward

        return output
    
    def __rmul__(self, other): # other * self (2 * a)
        return self * other
    
    def __truediv__(self, other): # self / other
        return self * other**-1
    
    def __neg__(self):
        return self * -1
    
    def __sub__(self, other):
        return self + (-other) # Calls on the negation method above
    
    def __radd__(self, other): # other + self
        return self + other
    
    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)

        output = Value(t, (self, ), 'tanh')

        def _backward():
            self.grad += (1 - t**2) * output.grad

        output._backward = _backward

        return output
    
    def exp(self): # raise e to the power of self
        x = self.data
        output = Value(math.exp(x), (self, ), 'exp')

        def _backward():
            self.grad += output.data * output.grad

        output._backward = _backward

        return output
        
    def backward(self):
        """
        Runs backpropagation on the entire network when passed the output node.
        """
        # List in topological order
        # Basically children to root, left to right
        topo = []
        # Set of visited nodes
        visited = set()

        def build_topo(root):
            if root not in visited:
                visited.add(root)
                for child in root._prev:
                    build_topo(child) # Recursive call
                topo.append(root)
        # Build list in topological order
        build_topo(self)

        # Sets the output's gradient
        self.grad = 1.0

        # Run backpropagation from output layer to input layer
        for node in reversed(topo):
            # Calling self._backward() for each node, which computes
            # the gradient(s) of its child(ren)
            node._backward()