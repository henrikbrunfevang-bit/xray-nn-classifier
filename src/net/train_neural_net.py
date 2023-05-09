import os
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from ray import tune
from src.constants import DEVICE, LEARNING_RATE, MAX_EPOCHS, MOMENTUM, NETWORK_SAVE_FILE
from src.net.neural_net import UltrasoundNet
from src.data.load_data import load_train_val_data

trainset, testset = load_train_val_data('/mnt/c/Users/henri/OneDrive/Documents/Uganda/uni/deep_learning/xray-nn-classifyer/dataset1/known_images')

def save_model(trained_net : nn.Module):
    torch.save(trained_net, NETWORK_SAVE_FILE)

def train_network(net : nn.Module, trainset : Dataset, batch_size=10):
    net.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    trainloader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8
    )

    for epoch in range(MAX_EPOCHS):  # loop over the dataset multiple times
        for i, data in enumerate(trainloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # print statistics
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {loss:.10f}')

    print('Finished Training')

def train_network_ray_tuning(config, checkpoint_dir=None):
    net = UltrasoundNet(dropout_p = config['dropout_p'])
    net.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=config["lr"], momentum=config["momentum"])

    if checkpoint_dir:
        model_state, optimizer_state = torch.load(
            os.path.join(checkpoint_dir, "checkpoint"))
        net.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)

    val_split_index = int(len(trainset) * 0.8)
    train_subset, val_subset = random_split(
        trainset, [val_split_index, len(trainset) - val_split_index]
    )

    trainloader = DataLoader(
        train_subset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=8
    )
    valloader = DataLoader(
        val_subset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=8
    )

    for epoch in range(MAX_EPOCHS):  # loop over the dataset multiple times
        for i, data in enumerate(trainloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # print statistics
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {loss:.10f}')
        
        val_loss = 0.0
        val_steps = 0
        total = 0
        correct = 0
        for i, data in enumerate(valloader, 0):
            with torch.no_grad():
                inputs, labels = data
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

                outputs = net(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                loss = criterion(outputs, labels)
                val_loss += loss.cpu().numpy()
                val_steps += 1

        with tune.checkpoint_dir(epoch) as checkpoint_dir:
            path = os.path.join(checkpoint_dir, "checkpoint")
            torch.save((net.state_dict(), optimizer.state_dict()), path)

        tune.report(loss=(val_loss / val_steps), accuracy=correct / total)

    print('Finished Training')


def test_accuracy(net : nn.Module, testset : Dataset, device="cpu"):

    testloader = DataLoader(
        testset, batch_size=10, shuffle=True, num_workers=2)

    predictions = []
    actual_labels = []

    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            predictions.extend(predicted)
            actual_labels.extend(labels)

    return correct / total, predictions, actual_labels
