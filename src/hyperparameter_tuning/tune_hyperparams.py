import os
import torch
from torch.utils.data import DataLoader
from src.data.load_data import load_train_data, load_test_set
from src.constants import DEVICE, SEARCH_SPACE_RAY, CPU_PER_TRIAL, GPU_PER_TRIAL
from src.net.train_neural_net import test_accuracy, train_network_ray_tuning, save_model
from src.net.neural_net import UltrasoundNet
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler


def tune_hyperparameters(data_dir, num_samples=10, max_num_epochs=10):
    data_dir = os.path.abspath("dataset1/known_images")
    load_train_data(data_dir)
    config = SEARCH_SPACE_RAY
    scheduler = ASHAScheduler(
        metric="loss",
        mode="min",
        max_t=max_num_epochs,
        grace_period=1,
        reduction_factor=2,
        )
    reporter = CLIReporter(
        parameter_columns=["lr", "batch_size", "dropout_p"],
        metric_columns=["loss", "accuracy", "training_iteration"])
    os.environ["RAY_memory_monitor_refresh_ms"] = "0"
    result = tune.run(
        train_network_ray_tuning,
        resources_per_trial={"cpu": CPU_PER_TRIAL, "gpu": GPU_PER_TRIAL},
        config=config,
        num_samples=num_samples,
        scheduler=scheduler,
        progress_reporter=reporter)

    best_trial = result.get_best_trial("loss", "min", "last")
    print("Best trial config: {}".format(best_trial.config))
    print("Best trial final validation loss: {}".format(
        best_trial.last_result["loss"]))
    print("Best trial final validation accuracy: {}".format(
        best_trial.last_result["accuracy"]))

    best_trained_model = UltrasoundNet()
    best_trained_model.to(DEVICE)

    best_checkpoint_dir = best_trial.checkpoint.dir_or_data
    model_state, optimizer_state = torch.load(os.path.join(
        best_checkpoint_dir, "checkpoint"))
    best_trained_model.load_state_dict(model_state)

    return best_trained_model
    
