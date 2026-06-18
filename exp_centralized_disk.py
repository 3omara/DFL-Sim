from node import node
from CNN import CNN
from noniidsplit import NonIIDSplit
from torch.utils.data import DataLoader
import torch
from globals import mnist_train, mnist_test
from tqdm import tqdm
import copy
from trainer.model import Model

if __name__ == "__main__":
    rounds = 1000
    node_count = 10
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

    # Assign the trainers
    trainers = []
    for node_id in range(node_count):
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

    for round in range(rounds):
        loss = 0
        for trainer in trainers[1:]:
            loss += trainer.train_round(Model.from_disk(0))
        # print(f"Average round loss: {loss/(len(trainers) - 1)}")
        avg_state = Model.from_disk(1).load_state_dict()
        n = len(trainers) - 1
        for k in avg_state:
             avg_state[k] /= n
        for idx in range(2, len(trainers)):
            model_state = Model.from_disk(idx).load_state_dict()
            for k in avg_state:
                avg_state[k] += model_state[k]/n
        trainers[0].model_info.save_state_dict(avg_state)
        if (round + 1)%100 == 0:
            avg_loss, acc = trainers[0].evaluate(test_loaders[0])
            print(f"Round: {round}, Acc: {acc}")