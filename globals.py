import numpy as np
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from typing import TypeAlias
import torch

StateDict: TypeAlias = dict[str, torch.Tensor]
rng1 = np.random.default_rng(42)
mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
mnist_test = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
STABILIZE_INT = 1