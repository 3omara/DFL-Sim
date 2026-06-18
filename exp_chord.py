from pyexpat import model

from node import node
from CNN import CNN
from noniidsplit import NonIIDSplit
from torch.utils.data import DataLoader
import torch
from globals import mnist_train, mnist_test
from tqdm import tqdm
import copy
from trainer.model import Model
import random
from chord.address import Address
from chord.chord import Local
from chord.tests import check_key_lookup
from chord.settings import SIZE
import socket
import time

if __name__ == "__main__":
    rounds = 4000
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

    # create addresses
    address_list = map(lambda addr: Address('127.0.0.1', addr), list(set(map(lambda x: random.randrange(40000,50000), range(10)))))
    # keep unique ones
    address_list = sorted(set(address_list))
    # hash the addresses
    hash_list 	 = list(map(lambda addr: addr.__hash__(), address_list))
    hash_list.sort()
    # create the nodes
    locals_list   = []
    for address in address_list[:]:
        try:
            if len(locals_list) == 0:
                local = Local(
                    local_address=address,
                    bandwidth=bw
                )
            else:
                # use a random already created peer's address
                # as a remote
                local = Local(
                    local_address=address, 
                    remote_address=locals_list[random.randrange(len(locals_list))].address_,
                    bandwidth=bw
                )
        except socket.error: # socket busy
            hash_list.remove(address.__hash__())
            address_list.remove(address)
            continue
        local.start()
        locals_list.append(local)
        time.sleep(0.1)

    # We need to give it some time to stabilize
    time.sleep(20)

    # Assign the trainers
    trainers = []
    for node_id, local in enumerate(locals_list):
            model_copy = copy.deepcopy(initial_model)
            torch.save(model_copy.state_dict(), f"./trainer/models/{str(node_id)}.pth")
            model_info = Model.from_disk(node_id)
            trainers.append(node(
                                node_id=node_id,
                                data_loader=train_loaders[node_id], 
                                criterion=torch.nn.CrossEntropyLoss(), 
                                optimizer_cls=optimizer_cls,
                                optimizer_kwargs=optimizer_kwargs, 
                                model_info=model_info, 
                                device=device
                            ))
            local.model = model_info


    # progress_bar = tqdm(range(rounds), desc="Training Progress")
    for round in range(rounds):
        loss = 0
        acc = 0
        for (trainer, local) in zip(trainers, locals_list):
            # Average local model updates received
            avg_state = local.model.load_state_dict()
            n = len(local.buffer)+1
            for k in avg_state:
                avg_state[k] /= n
            for model in local.buffer:
                model_state = model.load_state_dict()
                for k in avg_state:
                    avg_state[k] += model_state[k]/n

            local.buffer = []
            # Train a round
            loss += trainer.train_round()

            if (round + 1) % 100 == 0:
                node_avg_loss, node_acc = trainer.evaluate(test_loaders[0])
                acc += node_acc
                
        # Exchange new local updates
        for local in locals_list:
            sampled_hash = random.randrange(SIZE)
            target = local.find_successor(sampled_hash)
            # print(f"{local.id()} attempting to send a model update to {target.id()}")
            local.push(target)
        if (round + 1) % 100 == 0:
            print(f"Round: {round}, Loss: {loss/len(trainers)}")
            print(f"Round: {round}, Accuracy: {acc/len(trainers)}")
        # progress_bar.set_postfix({"Loss": f"{loss:.4f}"})
        # progress_bar.update(1)

    # check key lookup consistency
    # check_key_lookup(locals_list, hash_list)

    # shutdown peers
    for local in locals_list:
        msocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        msocket.connect((local.address_.ip, local.address_.port))
        msocket.sendall(('shutdown\r\n').encode("utf-8"))
        msocket.close()
