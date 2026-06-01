from pyexpat import model

from node import node
from CNN import CNN
from noniidsplit import NonIIDSplit
from torch.utils.data import DataLoader
import torch
from globals import mnist_train, mnist_test
from tqdm import tqdm
import copy

if __name__ == "__main__":
    rounds = 10000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    train_data_split = NonIIDSplit(dataset=mnist_train, alpha=1, num_clients=1)
    train_data_subsets = [torch.utils.data.Subset(mnist_train, indices) for indices in train_data_split]
    train_loaders = [DataLoader(subset, batch_size=32, shuffle=True) for subset in train_data_subsets]

    test_data_split = NonIIDSplit(dataset=mnist_test, alpha=1, num_clients=1)
    test_data_subsets = [torch.utils.data.Subset(mnist_test, indices) for indices in test_data_split]
    test_loaders = [DataLoader(subset, batch_size=32, shuffle=False) for subset in test_data_subsets]
    
    model_copy = copy.deepcopy(model)
    node1 = node(id=0, 
                 overlay=None, 
                 data_loader=train_loaders[0], 
                 criterion=torch.nn.CrossEntropyLoss(), 
                 optimizer=torch.optim.SGD(model_copy.parameters(), lr=0.01, momentum=0.9), 
                 model=model_copy, 
                 device=device)
    
    progress_bar = tqdm(range(rounds), desc="Training Progress")
    for round in range(rounds):
        loss = node1.train_round()
        progress_bar.set_postfix({"Loss": f"{loss:.4f}"})
        progress_bar.update(1)

    test_loss, test_accuracy = node1.evaluate(test_loaders[0])
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
