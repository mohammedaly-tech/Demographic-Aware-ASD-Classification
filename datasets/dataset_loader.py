import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing.canny_preprocessing import CEDPreprocessor

class ASDDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.dataframe = pd.read_csv(csv_file)
        self.transform = transform
        self.preprocessor = CEDPreprocessor()

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        image = cv2.imread(row['image_path'], cv2.IMREAD_GRAYSCALE)

        image = self.preprocessor.preprocess(image)

        if self.transform:
            image = self.transform(image=image)['image']

        label = torch.tensor(row['label'], dtype=torch.long)

        return image, label