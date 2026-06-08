from torch import nn
import torch.nn.functional as F
import time
import random
import traci

"""
    Sieć neuronowa, która zależnie od potrzeby generuje ciąg literowy sterujący siecią, albo wybiera jedną z faz
"""

def start_sumo(sumo_cfg_="C:/Users/mateu/Desktop/Sumo/2025-03-25-15-35-18/proste_skrzyz.sumocfg", gui=False):
    # Generate a random port to avoid conflicts

    # try:
    #     if traci.isLoaded():
    #         traci.close()
    #         time.sleep(1)
    # except:
    #     pass
    if gui:
        sumo_cmd = ["sumo-gui", "-c", sumo_cfg_]
    else:
        sumo_cmd = ["sumo", "-c", sumo_cfg_]

    traci.start(sumo_cmd)
    time.sleep(0.5)
    return True



def start_sumo2(sumo_cfg_="C:/Users/mateu/Desktop/Sumo/2025-03-25-15-35-18/proste_skrzyz.sumocfg", gui=False):
    if gui:
        sumo_cmd = ["sumo-gui", "-c", sumo_cfg_]
        traci.start(sumo_cmd)
    else:
        return 0


class StringGeneratorNet2(nn.Module):

    def __init__(self, in_features=14, num_outputs=28):
        super(StringGeneratorNet2, self).__init__()
        self.num_outputs = num_outputs
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, 512)
        self.signal_head = nn.Linear(512, num_outputs)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        signal_logits = self.signal_head(x)

        return signal_logits

class StringGeneratorNet1(nn.Module):
    """
    Neural network that generates traffic light control strings
    """

    def __init__(self, in_features=30, num_outputs=60):
        super(StringGeneratorNet1, self).__init__()
        self.num_outputs = num_outputs

        self.fc1 = nn.Linear(in_features, 128)
        self.fc2 = nn.Linear(128, 128)
        self.signal_head = nn.Linear(128, num_outputs)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        signal_logits = self.signal_head(x)

        return signal_logits

class StringGeneratorNet(nn.Module):
    """
    Neural network that generates traffic light control strings
    """

    def __init__(self, in_features=4, num_outputs=50):
        """
        Args:
            in_features: number of input features (vehicle counts + current signal state)
            num_outputs: total number of outputs (num_signals * num_signal_types)
        """
        super(StringGeneratorNet, self).__init__()
        self.num_outputs = num_outputs

        # Encoder layers
        self.fc1 = nn.Linear(in_features, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 256)

        # Signal generation layers
        self.signal_head = nn.Linear(256, num_outputs)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # Encode input features
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))

        # Generate signal probabilities
        signal_logits = self.signal_head(x)

        return signal_logits





class CriticNet(nn.Module):
    def __init__(self, in_features=4):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(in_features, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)  # Wyjściem jest przewidywana wartość nagrody

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ImprovedCriticNet(nn.Module):
    """
    Improved critic network for better value estimation
    """

    def __init__(self, in_features=4):
        super(ImprovedCriticNet, self).__init__()
        self.fc1 = nn.Linear(in_features, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)
