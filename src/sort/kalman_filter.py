import numpy as np

class KalmanFilter:
    def __init__(self):
        self.x = np.zeros((7, 1))
        self.P = np.eye(7)
        self.F = np.eye(7)
        self.H = np.zeros((4, 7))
        self.R = np.eye(4)
        self.Q = np.eye(7)

    def predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x

    def update(self, z):
        y = z - np.dot(self.H, self.x)
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        self.x = self.x + np.dot(K, y)
        self.P = self.P - np.dot(np.dot(K, self.H), self.P)
