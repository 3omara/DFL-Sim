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
import socket
import time

if __name__ == "__main__":
    rounds = 100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    train_data_split = NonIIDSplit(dataset=mnist_train, alpha=1, num_clients=10)
    train_data_subsets = [torch.utils.data.Subset(mnist_train, indices) for indices in train_data_split]
    train_loaders = [DataLoader(subset, batch_size=32, shuffle=True) for subset in train_data_subsets]

    test_data_split = NonIIDSplit(dataset=mnist_test, alpha=1, num_clients=10)
    test_data_subsets = [torch.utils.data.Subset(mnist_test, indices) for indices in test_data_split]
    test_loaders = [DataLoader(subset, batch_size=32, shuffle=False) for subset in test_data_subsets]
    

    
    # progress_bar = tqdm(range(rounds), desc="Training Progress")
    # for round in range(rounds):
    #     loss = node1.train_round()
    #     progress_bar.set_postfix({"Loss": f"{loss:.4f}"})
    #     progress_bar.update(1)

    # test_loss, test_accuracy = node1.evaluate(test_loaders[0])
    # print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

    # torch.save(node1.model.state_dict(), "model.pth")


    # create addresses
    address_list = map(lambda addr: Address('127.0.0.1', addr), list(set(map(lambda x: random.randrange(40000,50000), range(10)))))
    # keep unique ones
    address_list = sorted(set(address_list))
    # hash the addresses
    hash_list 	 = list(map(lambda addr: addr.__hash__(), address_list))
    hash_list.sort()
    # create the nodes
    locals_list   = []
    for i in range(0, len(address_list)):
        try:
            if len(locals_list) == 0:
                local = Local(address_list[i])
            else:
                # use a random already created peer's address
                # as a remote
                local = Local(address_list[i], locals_list[random.randrange(len(locals_list))].address_)
        except socket.error: # socket busy
            del hash_list[address_list[i].__hash__()]
        local.start()
        locals_list.append(local)
        time.sleep(0.1)

    # We need to give it some time to stabilize
    time.sleep(20)

    # Assign the trainers
    # node_id = 0
    # trainers = []
    # for local in locals_list:
    #         model_copy = copy.deepcopy(model)
    #         torch.save(model_copy.state_dict(), f"./trainer/models/{str(node_id)}")
    #         model_info = Model(node_id)
    #         trainers.append(node(
    #                             node_id=node_id,
    #                             data_loader=train_loaders[0], 
    #                             criterion=torch.nn.CrossEntropyLoss(), 
    #                             optimizer=torch.optim.SGD(model_copy.parameters(), lr=0.01, momentum=0.9), 
    #                             model_info=model_info, 
    #                             device=device
    #                         ))
    #         local.model = model_info
    #         node_id+=1
    
    # locals_list[0]    

    # check key lookup consistency
    check_key_lookup(locals_list, hash_list)

    # check data consistency with fuzzer
    #data_fusser(locals_list)

    # shutdown peers
    for local in locals_list:
        msocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        msocket.connect((local.address_.ip, local.address_.port))
        msocket.sendall(('shutdown\r\n').encode("utf-8"))
        msocket.close()
