import scipy.stats as stats
import numpy as np
from globals import rng1

class NonIIDSplit:
    def __init__(self, dataset, num_clients, alpha):
        self.dataset = dataset
        self.num_clients = num_clients
        self.alpha = alpha
        labels = self.dataset.targets.cpu().numpy()
        self.num_classes = len(np.unique(labels))
        self.class_indices = [np.where(labels == c)[0] for c in range(self.num_classes)]
        for c in range(self.num_classes):
            rng1.shuffle(self.class_indices[c])
        distribution = stats.dirichlet(alpha * np.ones(self.num_clients))
        self.proportions = [distribution.rvs()[0] for _ in range(self.num_classes)]
        self.client_data = self.load_data()

    def __iter__(self):
        return iter(self.client_data)
    
    def load_data(self):
        clients_data = [[] for _ in range(self.num_clients)]
        for c in range(self.num_classes):
            idx = self.class_indices[c]
            proportions = self.proportions[c]
            splits = (np.cumsum(proportions) * len(idx)).astype(int)
            splits[-1] = len(idx)
            prev = 0
            for client in range(self.num_clients):
                clients_data[client].extend(idx[prev:splits[client]])
                prev = splits[client]
        return clients_data




            
