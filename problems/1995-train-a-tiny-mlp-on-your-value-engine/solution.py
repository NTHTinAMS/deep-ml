import math
import random


# ---- provided: the scalar autograd engine from micrograd (do not change) ----
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only int or float powers"
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
    
    def zero_grad(self):
        visited = set()
        def dfs(v):
            v.grad = 0.0
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    dfs(child)
        dfs(self)
    
    def step(self, lr):
        visited = set()
        def dfs(v):
            v.data -= lr * v.grad
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    dfs(child)
        dfs(self)
        

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1
# ---- end provided ----


class Neuron:
    def __init__(self, nin):
        """nin weights, then a bias, each a Value drawn with random.uniform(-1, 1), in that order."""
        self.nin = nin
        self.weights = [Value(random.uniform(-1,1)) for i in range(nin)]
        self.bias = Value(random.uniform(-1,1))

    def __call__(self, x):
        """tanh of the weighted sum of the inputs plus the bias, as a Value."""
        sum = Value(0)
        for i in range(self.nin):
            sum += self.weights[i] * x[i]
        sum += self.bias 
        return sum.tanh()

    def parameters(self):
        """The weights, then the bias."""
        return [*self.weights, self.bias] 


class Layer:
    def __init__(self, nin, nout):
        """nout neurons, each taking nin inputs, created in order."""
        self.nin = nin
        self.nout = nout
        self.layer = [Neuron(nin) for i in range(nout)]

    def __call__(self, x):
        """Every neuron's output on x, in order; a single Value when the layer has one neuron."""
        if self.nout == 1:
            return self.layer[0](x)
        else:
            return [n(x) for n in self.layer]

    def parameters(self):
        """Every neuron's parameters, neuron by neuron."""
        return [p for n in self.layer for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        """Layers of sizes nouts, the first taking nin inputs, each the next one's input."""
        self.nin = nin
        self.nouts = nouts 
        self.mlp = [Layer(nin, nouts[0])] + [Layer(nouts[i], nouts[i+1]) for i in range(len(nouts)-1)]

    def __call__(self, x):
        """Run x through the layers in order."""
        for layer in self.mlp:
            x = layer(x)
        return x

    def parameters(self):
        """Every layer's parameters, layer by layer."""
        return [p for l in self.mlp for p in l.parameters()]


def train(model, xs, ys, steps, lr):
    """Full-batch gradient descent on the summed squared-error loss.

    Returns a list of `steps` floats: each step's loss, measured before that step's update.
    """
    output = []
    for step in range(steps):
        loss = Value(0)
        for k in range(len(xs)):
            loss += (model(xs[k])-ys[k])**2
        output.append(loss.data)

        loss.zero_grad()
        loss.backward()
        # loss.step(lr)
        for p in model.parameters():
            p.data -= lr * p.grad
    
    return output




