class Value:
    """
    Stores a single scalar value.
    """
    def __init__(self, data, _children=(), _op=""):
        self.data = data

        # The gradient is the derivative of the output
        # with respect to the current variable
        self.grad = 0.0

        # Tells us the Value objects used to create this Value
        # Interval variables for DAG graphs
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data})"
    
    def __add__(self, other):
        output = Value(self.data + other.data, (self, other), "+")
        return output
    
    def __mul__(self, other):
        output = Value(self.data * other.data, (self, other), "*")
        return output