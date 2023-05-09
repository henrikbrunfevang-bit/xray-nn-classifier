import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, io, transforms
from src.constants import IMAGE_TRANSFORMATIONS, IMAGE_TRANSFORMATIONS_UNSEEN

class TestDataset(Dataset):

    def __init__(self, main_dir : str, transform):
        self.main_dir = main_dir
        self.transform = transform
        data_df = pd.read_csv("./dataset2/image_classes.csv", header=0)
        self.labels = data_df["diagnosis (0-Normal, 1-Sick)"]
        self.image_paths = data_df["patient "]

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()
        
        img_loc = os.path.join(self.main_dir, f"{self.image_paths[index]}.png")
        image = io.read_image(img_loc)
        image = transforms.ToPILImage()(image)
        if self.transform:
            image = self.transform(image)
        item = (image, self.labels[index])

        return item

    def __len__(self):
        return len(self.image_paths)


def load_train_val_data(dir : str) -> Tuple[Dataset]:
    dataset = load_train_data(dir)
    trainset, valtest = random_split(dataset=dataset, lengths=[0.9, 0.1])
    return trainset, valtest

def load_train_data(dir : str) -> Dataset:
    return datasets.ImageFolder(root=dir, transform=IMAGE_TRANSFORMATIONS)

def load_test_set(dir : str) -> DataLoader:
    return TestDataset(dir, IMAGE_TRANSFORMATIONS_UNSEEN)

def show_first_image(dataloader : DataLoader) -> None:
    train_features, train_labels = next(iter(dataloader))
    print(f"Feature batch shape: {train_features.size()}")
    print(f"Labels batch shape: {train_labels.size()}")
    img = train_features[0].squeeze()
    label = train_labels[0]
    plt.imshow(img, cmap="gray")
    plt.show()
    print(f"Label: {label}")
