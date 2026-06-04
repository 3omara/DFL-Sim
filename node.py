import torch
from CNN import CNN

class node:
    def __init__(self, node_id, data_loader, criterion, optimizer, model_info, device):
        self.id_ = node_id
        self.data_loader = data_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.model_info = model_info
        self.device = device
        self.data_iter = iter(self.data_loader)
        self.total_loss = 0
        self.num_rounds = 0

    def get_total_loss(self):
        return self.total_loss / self.num_rounds if self.num_rounds > 0 else 0

    def train_round(self):

        model = CNN()
        model.load_state_dict(self.model_info.load_state_dict())
        model.train()
        
        try :
            data, target = next(self.data_iter)
        except StopIteration:
            print(f"Node {self.id_}: Data loader exhausted, resetting iterator.")
            self.data_iter = iter(self.data_loader)
            data, target = next(self.data_iter)
        
        data, target = data.to(self.device), target.to(self.device)
        self.optimizer.zero_grad()
        output = model(data)
        loss = self.criterion(output, target)
        loss.backward()
        self.optimizer.step()
        self.total_loss += loss.item()
        self.num_rounds += 1

        self.model_info.save_state_dict(model.state_dict())
        print(f"LOSS: {loss.item()}")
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