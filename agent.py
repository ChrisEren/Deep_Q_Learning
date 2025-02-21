import torch
import yaml
import random
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import argparse
import flappy_bird_gymnasium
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
        self.replay_memory_size = hyperparameters["replay_memory_size"]
        self.mini_batch_size = hyperparameters["mini_batch_size"]
        self.num_updates_per_step = hyperparameters["num_updates_per_step"]
        self.epsilon_init = hyperparameters["epsilon_init"]
        self.epsilon_decay = hyperparameters["epsilon_decay"]
        self.epsilon_min = hyperparameters["epsilon_min"]
        self.network_sync_rate = hyperparameters["network_sync_rate"]
        self.learning_rate = hyperparameters["learning_rate"]
        self.discount_factor_gamma = hyperparameters["discount_factor_gamma"]
        self.max_episode = hyperparameters["max_episode"]
        self.fc1_nodes = hyperparameters["fc1_nodes"]
        self.env_make_params = hyperparameters.get("env_make_params",{})
        self.enable_double_dqn = hyperparameters["enable_double_dqn"]
        self.enable_dueling_dqn = hyperparameters["enable_dueling_dqn"]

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

        # env = gymnasium.make(self.env_id, render_mode="human" if render else None)
        env = gymnasium.make(self.env_id, render_mode="human" if render else None, **self.env_make_params)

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

            # List to keep track of epsilon decay
            epsilon_history = []
        else:
            # Load learned policy
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        for episode in range(self.max_episode):
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            terminated = False
            truncated = False
            episode_reward = 0.0

            while not (terminated or truncated):
                # Next action:
                # (feed the observation to your agent here)
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                # Processing:
                new_state, reward, terminated, truncated, info = env.step(action.item())

                # Accmulate reward:
                episode_reward += reward

                # Convert new state and reward to tensors on device:
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    # Save experience to memory
                    memory.append((state, action, new_state, reward, terminated))
                    
                    if len(memory) > self.mini_batch_size:
                        for _ in range(self.num_updates_per_step):
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)
                        
                        # Decay epsilon
                        epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                        epsilon_history.append(epsilon)
                        
                        # Copy policy network to target network
                        step_count += 1
                        if step_count > self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            step_count = 0

                state = new_state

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
                    self.save_graph(rewards_per_episode, epsilon_history)
                    last_graph_update_time = current_time

        env.close()      
              
                    # Increment step count
            #         step_count += 1

            #     # Move to new state
            #     state = new_state

            # rewards_per_episode.append(episode_reward)

            # Save model when new best reward is obtained
            # if is_training:
            #     if episode % 1000 == 0:
            #         log_message = f"{datetime.now().strftime('%m-%d %H:%M:%S')}: Episode: {episode}, Reward: {episode_reward:0.1f}, Epsilon: {epsilon:0.4f}"
            #         print(log_message)
            #         with open(self.LOG_FILE, "a") as file:
            #             file.write(log_message + '\n')

            #         torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                
            #     # Update graph
            #     current_time = datetime.now()
            #     if current_time - last_graph_update_time > timedelta(seconds=10):
            #         self.save_graph(rewards_per_episode, epsilon_history)
            #         last_graph_update_time = current_time

            #     # If enough experience has been collected, update network in each step
            #     if len(memory) > self.mini_batch_size:
            #         # Sample experience from memory
            #         mini_batch = memory.sample(self.mini_batch_size)
            #         self.optimize(mini_batch, policy_dqn, target_dqn)

            #         # Decay epsilon
            #         epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
            #         epsilon_history.append(epsilon)

            #         # Copy policy network to target network
            #         if step_count > self.network_sync_rate:
            #             target_dqn.load_state_dict(policy_dqn.state_dict())
            #             step_count = 0

    def save_graph(self, rewards_per_episode, epsilon_history):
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
        plt.xlabel("Time Steps")
        plt.ylabel("Epsilon Decay")
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace=1.0, hspace=1.0)

        # Save plots
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # for state, action, new_state, reward, terminated in mini_batch:
        #     if terminated:
        #         target_q = reward
        #     else:
        #         with torch.no_grad():
        #             target_q = reward + self.discount_factor_gamma * target_dqn(new_state).max()

        #     current_q = policy_dqn(state)

        # Transpose the list of experiences and separate each element
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        # Stack tensors to create batch tensors
        states = torch.stack(states)

        actions = torch.stack(actions)

        new_states = torch.stack(new_states)

        rewards = torch.stack(rewards)

        terminations = torch.tensor(terminations).float().to(device)

        with torch.no_grad():
            if self.enable_double_dqn:
                best_actions_from_policy = policy_dqn(new_states).argmax(dim=1)

                target_q = rewards + (1 - terminations) * self.discount_factor_gamma * target_dqn(new_states).gather(dim=1, index=best_actions_from_policy.unsqueeze(dim=1)).squeeze()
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