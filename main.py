import torch
import matplotlib.pyplot as plt
from sklearn import metrics
from src.constants import DEVICE, NETWORK_SAVE_FILE
from src.data.load_data import load_train_val_data, load_test_set, show_first_image, load_train_data
from src.net.neural_net import UltrasoundNet
from src.net.train_neural_net import train_network, test_accuracy, save_model, testset
from torch.utils.data import DataLoader, random_split
from src.hyperparameter_tuning.tune_hyperparams import tune_hyperparameters
from src.label_unknowns.label_unknowns import label_unknowns

def run_ray_tune():
    net = tune_hyperparameters("dataset1/known_images")
    unseens_testset = load_test_set("dataset2/images")
    accuracy, predictions, actual_labels = test_accuracy(net, testset=testset, device=DEVICE)
    accuracy_unseen, predictions_unseen, actual_labels_unseen = test_accuracy(net, testset=unseens_testset, device=DEVICE)
    print(f"Accuracy : {accuracy}")
    print(f"Accuracy on unseen : {accuracy_unseen}")
    f = open("src/net/models/current_highest_accuracy.txt", "r")
    current_highest_test_acc_str = f.read()
    current_highest_test_acc = float(current_highest_test_acc_str) if current_highest_test_acc_str != '' else 0.0
    f.close()

    if accuracy > current_highest_test_acc:
        f = open("src/net/models/current_highest_accuracy.txt", "w")
        f.write(str(accuracy))
        f.close()
        save_model(net)
    save_model(net)

    confusion_matrix = metrics.confusion_matrix(actual_labels, predictions)
    print(confusion_matrix)

def predict_and_show_plot():
    net = torch.load(NETWORK_SAVE_FILE)
    accuracy, predictions, actual_labels = test_accuracy(net, testset=testset, device=DEVICE)
    confusion_matrix = metrics.confusion_matrix(actual_labels, predictions)
    print(confusion_matrix)

def main():
    #run_ray_tune()
    label_unknowns(NETWORK_SAVE_FILE, device=DEVICE)
    #predict_and_show_plot()

if __name__ == "__main__":
    main()