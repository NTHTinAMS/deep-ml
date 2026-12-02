import numpy as np


def relu(x):
    return np.maximum(x, 0)

def softmax(logits):
    logits_maxes = logits.max(axis=1, keepdims=True)
    norm_logits = logits - logits_maxes 
    counts = np.exp(norm_logits)
    counts_sum = np.sum(counts, axis=1, keepdims=True)
    counts_sum_inv = counts_sum ** -1
    probs = counts * counts_sum_inv
    return probs


class NeuralNetwork:
    '''
    Build a neural network from scratch using only NumPy.
    Required architecture: 784 → 128 (ReLU) → 10 (Softmax)
    '''
    def __init__(self, input_size=784, hidden_size=128, output_size=10, lr=0.01):
        '''
        Initialize network parameters.
        Use small random initialization (e.g., Xavier/He initialization).
        '''
        
        # TODO: Initialize weights and biases
        # Hint: Use np.random.randn() with proper scaling
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size 
        self.lr = lr
        
        def He_init(shape):
            return np.sqrt(2 / shape[0]) * np.random.randn(*shape)

        def Xavier_init(shape):
            return np.sqrt(2 / (shape[0] + shape[1])) * np.random.randn(*shape)
        
        self.W1 = He_init((input_size, hidden_size))
        self.b1 = np.zeros((1,hidden_size))
        
        self.W2 = Xavier_init((hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

        self.dw1 = np.zeros_like(self.W1)
        self.db1 = np.zeros_like(self.b1)
        self.dw2 = np.zeros_like(self.W2)
        self.db2 = np.zeros_like(self.b2)
    
    def forward(self, X):
        '''
        Forward pass through the network.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            probs: Class probabilities, shape (N, 10)
        
        Must cache intermediate values for backward pass!
        '''
        # TODO: Implement forward pass
        # Layer 1: X @ W1 + b1, then ReLU
        # Layer 2: hidden @ W2 + b2, then Softmax
        
        
        
        hidden = relu(X @ self.W1 + self.b1)
        probs = softmax(hidden @ self.W2 + self.b2)
    
        
        return probs
    
    def backward(self, X, y, probs):
        '''
        Backward pass - compute gradients for all parameters.
        
        Args:
            X: Input batch, shape (N, 784)
            y: True labels, shape (N,)
            probs: Predicted probabilities from forward pass, shape (N, 10)
        
        Returns:
            loss: Scalar cross-entropy loss
        
        Must update self.W1, self.b1, self.W2, self.b2 using computed gradients!
        '''
        # TODO: Implement backward pass
        # 1. Compute loss
        # 2. Compute gradient of loss w.r.t. softmax output
        # 3. Backprop through linear layer 2
        # 4. Backprop through ReLU
        # 5. Backprop through linear layer 1
        # 6. Update all parameters using gradients
        N = y.size
        hidden = relu(X @ self.W1 + self.b1)
        logits = hidden @ self.W2 + self.b2
        
        logprobs = np.log(probs)
        loss = np.sum(-logprobs[np.arange(N), y]) / N
        
        (dlogits := probs.copy())[np.arange(N), y] -= 1; dlogits /= N
        self.dw2 += hidden.T @ dlogits 
        self.db2 += np.sum(dlogits, axis=0)
        
        dhidden = dlogits @ self.W2.T
        self.dw1 += X.T @ np.where(hidden > 0, dhidden, 0) 
        self.db1 += np.where(hidden > 0, dhidden, 0).sum(axis=0)
        
        return loss
        
            
    def train_step(self, X, y):
        '''
        Complete training step: forward + backward + update.
        
        Args:
            X: Input batch, shape (N, 784)
            y: True labels, shape (N,)
        
        Returns:
            loss: Scalar loss value
        '''
        probs = self.forward(X)
        loss = self.backward(X, y, probs)
        
        def step():
            self.W1 -= self.dw1 * self.lr
            self.b1 -= self.db1 * self.lr
            self.W2 -= self.dw2 * self.lr
            self.b2 -= self.db2 * self.lr
            
            self.dw1.fill(0)
            self.db1.fill(0)
            self.dw2.fill(0)
            self.db2.fill(0)
        step()
        return loss
    
    def predict(self, X):
        '''
        Predict class labels.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            predictions: Predicted class labels, shape (N,)
        '''
        probs = self.forward(X)
        return np.argmax(probs, axis=1)