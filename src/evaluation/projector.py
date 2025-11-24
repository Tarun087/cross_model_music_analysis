import numpy as np

class Projector:
    def __init__(self, input_dim, target_dim=256):
        # Random Gaussian projection matrix
        self.W = np.random.normal(0, 1, (input_dim, target_dim)).astype("float32")

    def apply(self, vec):
        return vec @ self.W
