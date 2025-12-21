from nn import MLP

def main():
    # Input features
    x = [1.0, 2.0, -3.0]

    # Creates a Multi-Layer Perceptron with 3 input features,
    # and a layer architecture of 4 neurons, 4 neurons, 1 neuron
    n = MLP(3, [4, 4, 1])

    # Input features (training set)
    xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    ]

    # Expected outputs (training set)
    ys = [1.0, -1.0, -1.0, 1.0]

    # Optimization
    for k in range(100):
        # Forward pass through MLP
        ypred = [n(x) for x in xs]

        # Calculate the loss
        loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
        
        # Backward pass and reset gradients before step
        n.zero_grad()
        loss.backward()
        
        # Update parameters through gradient descent
        # Gradient vector points toward steepest ascent, but we are
        # aiming to reduce the loss function here, so we want to
        # actually go against the vector toward steepest *descent*
        for p in n.parameters():
            p.data += -0.1 * p.grad
        
        print(k, loss.data)

if __name__ == "__main__":
    main()