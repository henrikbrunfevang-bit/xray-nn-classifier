import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, io
from src.constants import IMAGE_HEIGHT, IMAGE_WIDTH
from natsort import natsorted


class UnlabeledDataset(Dataset):

    def __init__(self, main_dir : str, transform):
        self.main_dir = main_dir
        self.transform = transform
        all_imgs = os.listdir(main_dir)
        self.total_imgs = natsorted(all_imgs)

    def __getitem__(self, index):
        img_loc = os.path.join(self.main_dir, self.total_imgs[index])
        image = io.read_image(img_loc)
        image = transforms.ToPILImage()(image)
        if self.transform:
            image = self.transform(image)
        item = image
        return item, f"{index}.png"

    def __len__(self):
        return len(self.total_imgs)


def label_unknowns(network_path : str, device="cpu"):

    net = torch.load(network_path)

    testset = UnlabeledDataset("dataset1/unknown_images", 
                transforms.Compose([transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
                                    transforms.ToTensor()]))

    testloader = DataLoader(
        testset, batch_size=4, shuffle=False, num_workers=2)

    predictions_df = pd.DataFrame(columns=["patient" ,"diagnosis (0-Normal, 1-Sick)"])

    with torch.no_grad():
        for data in testloader:
            images, file_names = data
            images = images.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            for i in range(len(predicted)):
                predictions_df.loc[len(predictions_df)] = {
                    "patient" : file_names[i],
                    "diagnosis (0-Normal, 1-Sick)" : predicted[i].item()}
    
    predictions_df.to_csv("dataset1/predicted_unknown_lables.csv", index=False)