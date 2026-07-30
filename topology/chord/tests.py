from topology.chord.settings import SIZE
from topology.chord.address import inrange
from topology.chord.chord import Local
from topology.chord.remote import Remote
import random
import time
from trainer.model import Model

def check_key_lookup(peers: list[Local], hash_list: list[str]):
    # p1, p2 = random.sample(range(len(peers)), 2)
    # test_notify(peers[p1], peers[p2])
    print("Running key lookup consistency test")

    for key in range(SIZE):
        # select random node
        node = peers[random.randrange(len(peers))]
        print(f"Testing from node {Remote(node.address_).id()}")

        # get the successor
        # target: Remote = node.find_successor(key)
        # print(f"Successor of {key} is evaluated to be {target.id()}")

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
                        print(f"Successor of {key} is evaluated to be {target.id()}")
                        assert target.id() == hash_list[(i + 1) % len(peers)]
                        break

                    except Exception as e:
                        print(f"Fail number {tries}, {4 - tries} to abort")
                        tries += 1

                        if tries > 4:
                            raise e

                        time.sleep(1.5 ** tries)

    print("Finished key lookup consistency test, all good")

def test_model_exchange(peer1: Local, peer2: Local):
    print(f"Node {peer1.id()}'s buffer before transaction: {peer1.buffer}")
    peer2.model = Model(1)
    peer2.push(Remote(peer2.address_))
    time.sleep(1)
    print(f"Node {peer1.id()}'s buffer after transaction: {peer1.buffer}")
    assert peer1.buffer[0].id_ == peer2.model.id_

def test_notify(peer1: Local, peer2: Local):
    print(f"Node {peer2.id()} notifies node {peer1.id()}")
    print(f"Node {peer1.id()}'s predecessor before notification is {peer1.predecessor().id()}")
    peer2.notify(Remote(peer1.address_))
    time.sleep(0.1)
    print(f"Node {peer1.id()}'s predecessor after notification is {peer1.predecessor().id()}")
    assert peer1.predecessor().id() == peer2.id()