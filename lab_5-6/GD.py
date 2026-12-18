import numpy as np


class SGD:
    def __init__(self, learning_rate=0.01, momentum=0.9):
        self.lr = learning_rate
        self.momentum = momentum
        self.velocities = {}

    def step(self, parameters, gradients):
        # Використовуємо id словника або масиву W для ідентифікації конкретного шару
        param_id = id(parameters["W"])
        if param_id not in self.velocities:
            self.velocities[param_id] = {
                name: np.zeros_like(gradients[name]) for name in parameters
            }

        v = self.velocities[param_id]
        for name in parameters:
            v[name] = self.momentum * v[name] + self.lr * gradients[name]
            parameters[name] -= v[name]