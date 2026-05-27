import torch
from tqdm import tqdm

class Trainer:
    def __init__(self, model, optimizer, criterion, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def train_epoch(self, loader):
        self.model.train()

        total_loss = 0
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(loader):

            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            )

            self.optimizer.step()

            total_loss += loss.item()

            _, predicted = outputs.max(1)

            total_correct += predicted.eq(labels).sum().item()
            total_samples += labels.size(0)

        accuracy = 100.0 * total_correct / total_samples

        return total_loss / len(loader), accuracy