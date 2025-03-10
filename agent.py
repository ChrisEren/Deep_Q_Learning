import torch
import yaml
import random
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import argparse
# import flappy_bird_gymnasium
import gymnasium
from dqn import DQN
from experience_replay import ReplayMemory
from datetime import datetime, timedelta

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

matplotlib.use('Agg')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Agent:
    def __init__(self, hyperparameters_set):
        with open('hyperparameters.yaml', "r") as file:
            all_hyperpatameter_sets = yaml.safe_load(file)
            hyperparameters = all_hyperpatameter_sets[hyperparameters_set]
        
        self.hyperparameters_set = hyperparameters_set

        self.env_id = hyperparameters["env_id"]
        self.replay_memory_size = hyperparameters.get("replay_memory_size", 100000)
        self.mini_batch_size = hyperparameters.get("mini_batch_size", 64)
        self.num_updates_per_step = hyperparameters.get("num_updates_per_step", 1)
        self.epsilon_init = hyperparameters.get("epsilon_init", 0.5)
        self.epsilon_decay = hyperparameters.get("epsilon_decay", 0.9999)
        self.epsilon_min = hyperparameters.get("epsilon_min", 0.01)
        self.tau = hyperparameters.get("tau", 0.001)
        self.network_sync_rate = hyperparameters.get("network_sync_rate", 1000)
        self.learning_rate = hyperparameters.get("learning_rate", 0.0005)
        self.discount_factor_gamma = hyperparameters.get("discount_factor_gamma", 0.99)
        self.max_timestep = hyperparameters.get("max_timestep", 1000)
        self.max_episode = hyperparameters.get("max_episode", 100000)
        self.fc1_nodes = hyperparameters.get("fc1_nodes", 256)
        self.use_soft_update = hyperparameters.get("use_soft_update", True)
        self.enable_double_dqn = hyperparameters.get("enable_double_dqn", False)
        self.enable_dueling_dqn = hyperparameters.get("enable_dueling_dqn", False)
        self.env_make_params = hyperparameters.get("env_make_params",{})

        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameters_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameters_set}.pt")
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f"{self.hyperparameters_set}.png")
    
    def run(self, is_training=True, render=False):
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime('%m-%d %H:%M:%S')}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, "w") as file:
                file.write(log_message + '\n')

            # List to keep track of TD Loss
            td_loss_history = []

        # env = gymnasium.make(self.env_id, render_mode="human" if render else None)
        # env = gymnasium.make(self.env_id, render_mode="human" if render else None, **self.env_make_params)
        env = gymnasium.make(self.env_id, render_mode="human" if render else None,**self.env_make_params)

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        rewards_per_episode = []

        policy_dqn = DQN(num_states, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)
        
        if is_training:
            memory = ReplayMemory(self.replay_memory_size)

            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            # Track number of steps taken. Used for syncing policy => target network
            step_count = 0

            # Policy network optimizer
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate)
        else:
            # Load learned policy
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        for episode in range(self.max_episode):
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float)

            terminated = False
            truncated = False
            episode_reward = 0.0
            timestep = 0

            episode_losses = []

            while not (terminated or truncated) and timestep < self.max_timestep:
                timestep += 1

                # Next action:
                # (feed the observation to your agent here)
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0).to(device)).squeeze().argmax()

                # Processing:
                new_state, reward, terminated, truncated, info = env.step(action.item())

                # Accmulate reward:
                episode_reward += reward

                # Convert new state and reward to tensors on device:
                new_state = torch.tensor(new_state, dtype=torch.float)
                reward = torch.tensor(reward, dtype=torch.float)

                if is_training:
                    # Save experience to memory
                    memory.append((state, action.cpu(), new_state, reward, terminated))
                    
                    if len(memory) > self.mini_batch_size:
                        for _ in range(self.num_updates_per_step):
                            mini_batch = memory.sample(self.mini_batch_size)
                            loss_value = self.optimize(mini_batch, policy_dqn, target_dqn)
                            episode_losses.append(loss_value)
                        
                        # Copy policy network to target network
                        if self.use_soft_update:
                            for target_param, policy_param in zip(target_dqn.parameters(), policy_dqn.parameters()):
                                target_param.data.copy_(target_param.data * (1.0 - self.tau) + policy_param.data * self.tau)
                        else:
                            step_count += 1
                            if step_count > self.network_sync_rate:
                                target_dqn.load_state_dict(policy_dqn.state_dict())
                                step_count = 0
                                
                state = new_state

                if timestep >= self.max_timestep:
                    truncated = True

            if is_training:
                if episode_losses:
                    avg_loss = sum(episode_losses) / len(episode_losses)
                else:
                    avg_loss = 0.0
                td_loss_history.append(avg_loss)

                # Decay epsilon
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

            rewards_per_episode.append(episode_reward)

            if is_training and episode % 1000 == 0:
                log_message = f"{datetime.now().strftime('%m-%d %H:%M:%S')}: Episode: {episode}, Reward: {episode_reward:0.1f}, Epsilon: {epsilon:0.4f}"
                print(log_message)
                with open(self.LOG_FILE, "a") as file:
                    file.write(log_message + '\n')
                torch.save(policy_dqn.state_dict(), self.MODEL_FILE)

            if is_training:
                current_time = datetime.now()
                if current_time - last_graph_update_time > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, td_loss_history)
                    last_graph_update_time = current_time

        env.close()      

    def save_graph(self, rewards_per_episode, td_loss_history):
        fig = plt.figure(1)

        # Plot average rewards vs episodes
        mean_rewards = np.zeros(len(rewards_per_episode))
        for i in range(len(mean_rewards)):
            mean_rewards[i] = np.mean(rewards_per_episode[max(0, i-999):(i+1)])
        plt.subplot(1, 2, 1)
        plt.xlabel("Episodes")
        plt.ylabel("Mean Rewards")
        plt.plot(mean_rewards)

        # Plot epsilon decay vs episodes
        plt.subplot(1, 2, 2)
        plt.xlabel("Episodes")
        plt.ylabel("TD Loss")
        plt.plot(td_loss_history)

        plt.subplots_adjust(wspace=1.0, hspace=1.0)

        # Save plots
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Transpose the list of experiences and separate each element
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        # Stack tensors to create batch tensors
        states = torch.stack(states).to(device)

        actions = torch.stack(actions).to(device)

        new_states = torch.stack(new_states).to(device)

        rewards = torch.stack(rewards).to(device)

        terminations = torch.tensor(terminations, dtype=torch.float).to(device)

        with torch.no_grad():
            if self.enable_double_dqn:
                best_actions_from_policy = policy_dqn(new_states).argmax(dim=1)

                target_q = rewards + (1 - terminations) * self.discount_factor_gamma * target_dqn(new_states).gather(dim=1, index=best_actions_from_policy.unsqueeze(dim=1)).squeeze(dim=1)
            else:
                # Calculate target Q values
                target_q = rewards + (1 - terminations) * self.discount_factor_gamma * target_dqn(new_states).max(dim=1)[0]

        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # Compute loss for the whole minibatch
        loss = self.loss_fn(current_q, target_q)

        # Optimize the model
        self.optimizer.zero_grad()    # Clear gradients
        loss.backward()               # Compute gradients
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=1.0)
        self.optimizer.step()         # Update weights and biases

        return loss.item()

if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument('hyperparameters', help='')
    parser.add_argument("--train", action="store_true", help="Training mode.")
    args = parser.parse_args()

    dql = Agent(hyperparameters_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)