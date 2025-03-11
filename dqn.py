import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64, enable_dueling_dqn=False):
        super(DQN, self).__init__()

        self.enable_dueling_dqn = enable_dueling_dqn

        self.fc1 = nn.Linear(state_dim, hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        if self.enable_dueling_dqn:
            # Value Function
            self.fc_value = nn.Linear(hidden_dim, 64)
            self.value = nn.Linear(64, 1)

            # Advantage Function
            self.fc_advantages = nn.Linear(hidden_dim, 64)
            self.advantages = nn.Linear(64, action_dim)
        else:
            self.output = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        if self.enable_dueling_dqn:
            # Value calculations
            value = F.relu(self.fc_value(x))
            Value = self.value(value)

            # Advantage calculations
            advantages = F.relu(self.fc_advantages(x))
            Advantages = self.advantages(advantages)

            Q = Value + Advantages - torch.mean(Advantages,dim=1, keepdim=True)
        else:
            Q = self.output(x)

        return Q
    
if __name__ == "__main__":
    # Example usage of DQN
    state_dim = 8  # Example state dimension
    action_dim = 4  # Example number of actions
    net = DQN(state_dim, action_dim)