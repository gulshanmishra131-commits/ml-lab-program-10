import numpy as np
class NeuralNetwork:
def __init__(self):
self.W1 = np.random.randn(4, 2) * 0.1
self.b1 = np.zeros((4, 1))
self.W2 = np.random.randn(1, 4) * 0.1
self.b2 = np.zeros((1, 1))
def sigmoid(self, z):
return 1 / (1 + np.exp(-np.clip(z, -250, 250)))
def sigmoid_deriv(self, z):
s = self.sigmoid(z)
return s * (1 - s)
def forward(self, X):
self.z1 = np.dot(self.W1, X) + self.b1
self.a1 = self.sigmoid(self.z1)
self.z2 = np.dot(self.W2, self.a1) + self.b2
self.a2 = self.sigmoid(self.z2)
return self.a2
def backward(self, X, y, output, learning_rate=1.0):
m = X.shape[1]
dz2 = output - y
dW2 = (1/m) * np.dot(dz2, self.a1.T)
db2 = (1/m) * np.sum(dz2, axis=1, keepdims=True)
da1 = np.dot(self.W2.T, dz2)
dz1 = da1 * self.sigmoid_deriv(self.z1)
dW1 = (1/m) * np.dot(dz1, X.T)
db1 = (1/m) * np.sum(dz1, axis=1, keepdims=True)
self.W2 -= learning_rate * dW2
self.b2 -= learning_rate * db2
self.W1 -= learning_rate * dW1
self.b1 -= learning_rate * db1
def train(self, X, y, epochs=10000):
for epoch in range(epochs):
output = self.forward(X)
self.backward(X, y, output)
if epoch % 2000 == 0:
loss = np.mean((y - output) ** 2)
print(f"Epoch {epoch}, Loss: {loss:.4f}")
X = np.array([[0,0], [0,1], [1,0], [1,1]]).T
y = np.array([[0], [1], [1], [0]]).T

Department of CSE, SNPSU 2026-27 8
nn = NeuralNetwork()
nn.train(X, y)
print("\nPredictions:")
print(nn.forward(X))
