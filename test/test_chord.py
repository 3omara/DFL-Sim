import random
import time
from torch.utils.data import DataLoader
import torch

from topology.node import randomly_init_topology
from topology.chord.settings import SIZE
from topology.chord.address import inrange, ChordAddress as Address
from topology.chord.chord import Local
from topology.chord.remote import ChordRemote as Remote
from noniidsplit import NonIIDSplit
from globals import mnist_train, mnist_test, rng1



def test_key_lookup():
    peers = []
    num_nodes = 10
    train_data_split = NonIIDSplit(dataset=mnist_train, alpha=1, num_clients=num_nodes)
    train_data_subsets = [torch.utils.data.Subset(mnist_train, indices) for indices in train_data_split]
    train_loaders = [DataLoader(subset, batch_size=32, shuffle=True) for subset in train_data_subsets]

    client_kwargs = [{
        "model": None,
        "trainer_kwargs": {
            "train_loader": train_loaders[i],
            "criterion": torch.nn.CrossEntropyLoss(),
            "optimizer_cls": torch.optim.SGD,
            "optimizer_kwargs": {"lr":0.01, "momentum":0.9},
            "device": "cpu"
        }
    } for i in range(num_nodes)]

    while not (len(peers) > num_nodes/2):
        peers = randomly_init_topology(
            num_nodes= num_nodes,
            client_cls=Local,
            address_cls=Address,
            client_kwargs=client_kwargs,
            rng=rng1
        ) 

    time.sleep(20)
    hash_list = list(map(lambda peer: peer.address_.__hash__(), peers))

    for key in range(SIZE):
        # select random node
        node = peers[random.randrange(len(peers))]
        print(f"Testing from node {Remote(node.address_).id()}")

        for i in range(len(peers)):
            if inrange(
                key,
                hash_list[i] + 1,
                hash_list[(i + 1) % len(peers)] + 1
            ):
                print(f"Successor of {key} should be {hash_list[(i + 1) % len(peers)]}")
                tries = 1

                while True:
                    try:
                        target: Remote = node.find_successor(key)
                        assert target.id() == hash_list[(i + 1) % len(peers)]
                        break

                    except Exception as e:
                        tries += 1

                        if tries > 4:
                            raise e

                        time.sleep(1.5 ** tries)

    for peer in peers:
        peer.shutdown()

# def test_model_exchange(peer1: Local, peer2: Local):
#     print(f"Node {peer1.id()}'s buffer before transaction: {peer1.buffer}")
#     peer2.model = Model(1)
#     peer2.push(Remote(peer2.address_))
#     time.sleep(1)
#     print(f"Node {peer1.id()}'s buffer after transaction: {peer1.buffer}")
#     assert peer1.buffer[0].id_ == peer2.model.id_

# def test_notify(peer1: Local, peer2: Local):
#     print(f"Node {peer2.id()} notifies node {peer1.id()}")
#     print(f"Node {peer1.id()}'s predecessor before notification is {peer1.predecessor().id()}")
#     peer2.notify(Remote(peer1.address_))
#     time.sleep(0.1)
#     print(f"Node {peer1.id()}'s predecessor after notification is {peer1.predecessor().id()}")
#     assert peer1.predecessor().id() == peer2.id()