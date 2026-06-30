import torch
from CNN import CNN
from trainer.model import Model
from globals import *
from torch.utils.data import DataLoader
import threading

train_test_mutex = threading.Lock()

class Trainer:
    def __init__(self, 
                 train_loader:DataLoader, 
                 criterion, 
                 optimizer_cls, 
                 optimizer_kwargs, 
                 device):
        self.train_loader = train_loader
        self.criterion = criterion
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs
        self.device = device
        self.train_loader_iter = iter(self.train_loader)
        # self.total_loss = 0
        # self.num_rounds = 0

    # def get_total_loss(self):
    #     return self.total_loss / self.num_rounds if self.num_rounds > 0 else 0

    def train_local_steps(self, state_dict: StateDict, num_steps: int = 1) -> StateDict:
        with train_test_mutex:
            model = CNN()
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.train()

            optimizer = self.optimizer_cls(model.parameters(), **self.optimizer_kwargs)
            
            for _ in range(num_steps):
                try :
                    data, target = next(self.train_loader_iter)
                except StopIteration:
                    # print(f"Node {self.id_}: Data loader exhausted, resetting iterator.")
                    self.train_loader_iter = iter(self.train_loader)
                    data, target = next(self.train_loader_iter)
                
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = model(data)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()
                # self.total_loss += loss.item()
                # self.num_rounds += 1
            
            model.to("cpu")
            new_state_dict = model.state_dict()

            del model, optimizer
            if self.device != "cpu":
                torch.cuda.empty_cache()
            # print(f"LOSS: {loss.item()}")
            return new_state_dict
    
class Tester:
    def __init__(self, test_loader:DataLoader, criterion, device):
        self.test_loader = test_loader
        self.device = device
        self.criterion = criterion

    def evaluate(self, state_dict: StateDict) -> tuple[float, float]:
        with train_test_mutex:
            model = CNN()
            model.load_state_dict(state_dict)
            model.eval()
            total_loss = 0
            correct = 0

            with torch.no_grad():
                for data, target in self.test_loader:
                    data, target = data.to(self.device), target.to(self.device)

                    output = model(data)
                    loss = self.criterion(output, target)

                    total_loss += loss.item() * data.size(0)

                    pred = output.argmax(dim=1)
                    correct += (pred == target).sum().item()

            avg_loss = total_loss / len(self.test_loader.dataset)
            accuracy = correct / len(self.test_loader.dataset)

            return avg_loss, accuracy