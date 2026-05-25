import torch
import torch.nn as nn
import torch.nn.functional as F

class FeedForwardNN(nn.Module):
    """
    A standard fully connected neural network (Multi-Layer Perceptron).
    Commonly used for classification or regression on tabular data.
    """
    def __init__(self, input_size, hidden_size, num_classes):
        super(FeedForwardNN, self).__init__()
        # Define the layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Define the forward pass (how data flows through the network)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out


class SimpleCNN(nn.Module):
    """
    A standard Convolutional Neural Network (CNN).
    Commonly used for image processing and computer vision tasks.
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # Convolutional layers (in_channels, out_channels, kernel_size)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        # Assuming input image size is 32x32 (e.g., CIFAR-10 dataset)
        # After two max pools (downsampling by 2 twice), size is 32 -> 16 -> 8
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # First conv block
        x = self.pool(F.relu(self.conv1(x)))
        # Second conv block
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten the output for the fully connected layers
        x = x.view(-1, 32 * 8 * 8) 
        
        # Fully connected block
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Example of how to instantiate these models ---
if __name__ == "__main__":
    # Test FeedForward
    ff_model = FeedForwardNN(input_size=784, hidden_size=256, num_classes=10)
    print("FeedForward Architecture:\n", ff_model)

    # Test CNN
    cnn_model = SimpleCNN(num_classes=10)
    print("\nCNN Architecture:\n", cnn_model)