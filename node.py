import torch
from CNN import CNN
from trainer.model import Model

class node:
    def __init__(self, node_id, data_loader, criterion, optimizer_cls, optimizer_kwargs, model_info, device):
        self.id_ = node_id
        self.data_loader = data_loader
        self.criterion = criterion
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs
        self.model_info = model_info
        self.device = device
        self.data_iter = iter(self.data_loader)
        self.total_loss = 0
        self.num_rounds = 0

    def get_total_loss(self):
        return self.total_loss / self.num_rounds if self.num_rounds > 0 else 0

    def train_round(self, model_info: Model = None):

        info = model_info or self.model_info
        model = CNN()
        model.load_state_dict(info.load_state_dict())
        model.to(self.device)
        model.train()

        optimizer = self.optimizer_cls(model.parameters(), **self.optimizer_kwargs)
        
        try :
            data, target = next(self.data_iter)
        except StopIteration:
            print(f"Node {self.id_}: Data loader exhausted, resetting iterator.")
            self.data_iter = iter(self.data_loader)
            data, target = next(self.data_iter)
        
        data, target = data.to(self.device), target.to(self.device)
        optimizer.zero_grad()
        output = model(data)
        loss = self.criterion(output, target)
        loss.backward()
        optimizer.step()
        self.total_loss += loss.item()
        self.num_rounds += 1
        
        model.to("cpu")
        self.model_info.save_state_dict(model.state_dict())

        del model, optimizer
        if self.device != "cpu":
            torch.cuda.empty_cache()
        # print(f"LOSS: {loss.item()}")
        return loss.item()

    def evaluate(self, test_loader):
        model = CNN()
        model.load_state_dict(self.model_info.load_state_dict())
        model.eval()
        total_loss = 0
        correct = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = model(data)
                loss = self.criterion(output, target)

                total_loss += loss.item() * data.size(0)

                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()

        avg_loss = total_loss / len(test_loader.dataset)
        accuracy = correct / len(test_loader.dataset)

        return avg_loss, accuracy