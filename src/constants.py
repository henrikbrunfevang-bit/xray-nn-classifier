from torchvision import transforms
from ray import tune

IMAGE_CHANNELS = 3
IMAGE_WIDTH = 488
IMAGE_HEIGHT = 390

POOLING_LAYER_KERNEL = 2
POOLING_LAYER_STRIDE = 2

CONV_LAYER_STRIDE = 1
CONV_LAYER_KERNEL = 5

FC_INPUT_SIZE = (
    (IMAGE_WIDTH - (CONV_LAYER_KERNEL - 1))
    * (IMAGE_HEIGHT - (CONV_LAYER_KERNEL - 1))
    / POOLING_LAYER_KERNEL
    * IMAGE_CHANNELS
)
LEARNING_RATE = 0.01
MOMENTUM = 0.9
MAX_EPOCHS = 10

SEARCH_SPACE_RAY = {
    'lr' : tune.choice([0.05, 0.01, 0.005, 0.001]),
    'momentum' : tune.choice([0.7, 0.8, 0.9]),
    'batch_size' : tune.choice([4, 8, 12]),
    'dropout_p' : tune.choice([0.1, 0.15, 0.2])
}

IMAGE_TRANSFORMATIONS = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH), antialias=True),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0.17), (0.17))
    ])

IMAGE_TRANSFORMATIONS_UNSEEN = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH), antialias=True),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0.17), (0.17))
    ])

DEVICE = "cpu"
# DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

NETWORK_SAVE_FILE = "src/net/models/trained_net.pth"

CPU_PER_TRIAL = 8
GPU_PER_TRIAL = 0
