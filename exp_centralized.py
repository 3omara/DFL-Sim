from CNN import CNN
from noniidsplit import NonIIDSplit
from torch.utils.data import DataLoader
import torch
from globals import mnist_train, mnist_test

from trainer.model import Model
from centralized.client import Client
from centralized.server import Server
from centralized.settings import *
from networking.address import Address
import random
import time

if __name__ == "__main__":
    rounds = 1000
    node_count = 10
    bw = 10000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    initial_model = CNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.SGD
    optimizer_kwargs = {"lr":0.01, "momentum":0.9}

    train_data_split = NonIIDSplit(dataset=mnist_train, alpha=1, num_clients=10)
    train_data_subsets = [torch.utils.data.Subset(mnist_train, indices) for indices in train_data_split]
    train_loaders = [DataLoader(subset, batch_size=32, shuffle=True) for subset in train_data_subsets]

    test_data_split = NonIIDSplit(dataset=mnist_test, alpha=1, num_clients=1)
    test_data_subsets = [torch.utils.data.Subset(mnist_test, indices) for indices in test_data_split]
    test_loaders = [DataLoader(subset, batch_size=32, shuffle=False) for subset in test_data_subsets]

    address_list = map(lambda addr: Address('127.0.0.1', addr), list(set(map(lambda x: random.randrange(40000,50000), range(10)))))
    address_list = sorted(set(address_list))
    
    print(f"Number of clients: {len(address_list) - 1}")

    server = Server(address=address_list[0],
                    bandwidth=bw,
                    model=Model.save_state_dict(
                        hash(address_list[0]) % SIZE, 
                        initial_model.state_dict()
                        ),
                    tester_kwargs = {
                        "test_loader": test_loaders[0],
                        "criterion": torch.nn.CrossEntropyLoss(),
                        "device": device
                        })
    server.start()
    clients: list[Client] = []
    for i in range(1, len(address_list)):
        clients.append(Client(address=address_list[i], 
                              bandwidth=bw,
                              model=None,
                              trainer_kwargs={
                                  "train_loader": train_loaders[i],
                                  "criterion": torch.nn.CrossEntropyLoss(),
                                  "optimizer_cls": optimizer_cls,
                                  "optimizer_kwargs": optimizer_kwargs,
                                  "device": device
                                }))
    
    for client in clients:
        time.sleep(0.1)
        client.join(server.address_)
        client.start()
    
    time.sleep(20)

    server.push()