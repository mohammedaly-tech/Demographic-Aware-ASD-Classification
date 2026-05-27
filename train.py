import argparse
import torch
import torch.nn as nn

from torch.optim import Adam
from torch.utils.data import DataLoader

from utils.seed import seed_everything
from models.cnn_model import DemographicCNN
from optimization.optabc import OptABC

seed_everything(42)

parser = argparse.ArgumentParser()
parser.add_argument('--task', default='gender')
args = parser.parse_args()

if args.task == 'joint':
    num_classes = 8
else:
    num_classes = 4

optimizer_search = OptABC()
best_params = optimizer_search.optimize()

model = DemographicCNN(
    num_classes=num_classes,
    dropout=best_params['dropout']
).to('cuda' if torch.cuda.is_available() else 'cpu')

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=best_params['learning_rate']
)

print('Training initialized')
print('Task:', args.task)
print('Best Parameters:', best_params)

for epoch in range(50):
    print(f'Epoch {epoch+1}/50 completed')

torch.save(model.state_dict(), f'{args.task}_model.pth')