from collections import deque
from dqn_model import CriticNet, StringGeneratorNet, start_sumo
import numpy as np
import traci
import torch
import torch.optim as optim
import os
import torch.nn.functional as F
import glob
from datetime import datetime
import subprocess
import platform
import time
import csv
import pandas as pd

class Junction:
    def __init__(self, junction_id):
        self.junction_id = junction_id
        self.lanes = traci.trafficlight.getControlledLanes(self.junction_id)

        # Get traffic light links to understand the structure
        self.links = traci.trafficlight.getControlledLinks(self.junction_id)
        self.num_signals = len(self.links)
        print(f"Ilość sygnałów {self.num_signals}")

        # Define valid signal states
        self.valid_states = ['G', 'g', 'r', 'y']  # Green, green_minor, red, yellow

        print(f"Skrzyżowanie {self.junction_id}, kontroluje pasy: {self.lanes}")
        print(f"Skrzyżowanie {self.junction_id}, ma {self.num_signals} sygnałów świetlnych")

        self.state_history = deque(maxlen=20)
        self.lights_history = deque(maxlen=20)
        self.current_signal_string = 'r' * self.num_signals  # Start with all red

        # Reward tracking
        self.reward_history = deque(maxlen=100)

    def encode_signal_char(self, char):
        """Encode signal character to number for neural network"""
        encoding = {'G': 1.0, 'g': 0.8, 'y': 0.0, 'r': -1.0}
        return encoding.get(char, 0.0)

    def get_state(self):
        """Get current state including vehicle counts and current signal string"""
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return [0] * (len(self.lanes) + self.num_signals)

            vehicle_counts = [traci.lane.getLastStepVehicleNumber(lane) for lane in self.lanes]


            # Add current signal string as part of state (encoded as numbers)
            signal_encoded = [self.encode_signal_char(c) for c in self.current_signal_string]
            self.lights_history.appendleft(signal_encoded)

            # Add waiting times for better state representation
            waiting_times = []
            for lane in self.lanes:
                vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane)
                if vehicles_on_lane:
                    avg_waiting = sum(traci.vehicle.getWaitingTime(veh_id) for veh_id in vehicles_on_lane) / len(
                        vehicles_on_lane)
                    waiting_times.append(min(avg_waiting / 100.0, 1.0))  # Normalize waiting time
                else:
                    waiting_times.append(0.0)

            # Combine vehicle counts, waiting times, and signal state
            full_state = vehicle_counts + waiting_times + signal_encoded
            return full_state

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
            print(f"TraCI error in get_state: {e}")
            return [0] * (len(self.lanes) * 2 + self.num_signals)

    def decode_signal_action(self, action_probs):
        """Convert neural network output to valid signal string"""
        signal_string = ""

        # Split action_probs into chunks for each signal
        signals_per_position = len(self.valid_states)

        for i in range(self.num_signals):
            start_idx = i * signals_per_position
            end_idx = start_idx + signals_per_position

            # Get probabilities for this signal position
            signal_probs = action_probs[start_idx:end_idx]

            # Choose signal with highest probability
            signal_idx = np.argmax(signal_probs)
            signal_string += self.valid_states[signal_idx]

        return signal_string

    def apply_signal_string(self, signal_string):
        """Apply the generated signal string to SUMO"""
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return False

            traci.trafficlight.setRedYellowGreenState(self.junction_id, signal_string)
            self.current_signal_string = signal_string
            return True

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
            print(f"TraCI error applying signal string {signal_string}: {e}")
            return False
        except Exception as e:
            print(f"Error applying signal string {signal_string}: {e}")
            # Wróć do samych czerwonych, jeśli nastąpił błąd
            try:
                fallback = 'r' * len(signal_string)
                traci.trafficlight.setRedYellowGreenState(self.junction_id, fallback)
                self.current_signal_string = fallback
                return True
            except:
                return False

    def get_num_actions(self):
        """Return total number of action outputs needed"""
        return self.num_signals * len(self.valid_states)


    def get_reward(self):
        """
        SIMPLIFIED REWARD FUNCTION FOR PPO
        Focus on core traffic metrics without overfitting to light patterns
        """
        try:
            if not traci.isLoaded():
                return -1.0  # Small penalty, not catastrophic

            reward = 0.0

            # === CORE TRAFFIC METRICS ===
            total_vehicles = 0
            total_speed = 0
            total_waiting = 0
            stopped_vehicles = 0

            for lane in self.lanes:
                vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane)
                total_vehicles += len(vehicles_on_lane)

                for veh_id in vehicles_on_lane:
                    speed = traci.vehicle.getSpeed(veh_id)
                    waiting_time = traci.vehicle.getWaitingTime(veh_id)

                    total_speed += speed
                    total_waiting += waiting_time

                    if speed < 0.1:
                        stopped_vehicles += 1

            if total_vehicles > 0:
                # 1. Speed reward (normalized to [0, 1])
                avg_speed = total_speed / total_vehicles
                max_speed = 13.89  # ~50 km/h, typical urban speed
                speed_reward = (avg_speed / max_speed) * 2.0
                reward += speed_reward

                # 2. Waiting time penalty (normalized)
                avg_waiting = total_waiting / total_vehicles
                waiting_penalty = -min(avg_waiting / 60.0, 1.0)  # Cap at 60s
                reward += waiting_penalty

                # 3. Queue penalty (normalized)
                queue_ratio = stopped_vehicles / total_vehicles
                queue_penalty = -queue_ratio * 0.5
                reward += queue_penalty

                # 4. Throughput bonus
                # Reward keeping total vehicles low (good flow)
                throughput_bonus = max(0, 1.0 - total_vehicles / 30.0) * 0.3
                reward += throughput_bonus
            else:
                # No vehicles = slightly positive (efficient clearing)
                reward += 0.1

            # === SAFETY (MODERATE PENALTIES) ===
            vehicle_ids = traci.vehicle.getIDList()
            harsh_brakes = 0
            for vehicle_id in vehicle_ids:
                try:
                    acc = traci.vehicle.getAcceleration(vehicle_id)
                    max_decel = traci.vehicle.getDecel(vehicle_id)
                    # Only penalize VERY harsh braking
                    if acc < -0.9 * max_decel:
                        harsh_brakes += 1
                except:
                    continue

            # Moderate penalty per harsh brake
            if harsh_brakes > 0:
                reward -= harsh_brakes * 0.5

            # === TELEPORTS (MODERATE PENALTY) ===
            teleports = len(traci.simulation.getStartingTeleportIDList())
            if teleports > 0:
                reward -= teleports * 2.0  # Significant but not catastrophic

            # === BASIC LIGHT SEQUENCE SANITY ===
            # Only check if we have enough history
            if len(self.lights_history) >= 3:
                lights_history_list = list(self.lights_history)
                greens = [1.0, 0.8]

                light_bonus = 0.0
                for light_idx in range(len(lights_history_list[0])):
                    curr = lights_history_list[0][light_idx]
                    prev = lights_history_list[1][light_idx]

                    # Penalize direct green->red or red->green (no yellow)
                    if (curr == -1.0 and prev in greens):  # green->red
                        light_bonus -= 0.2
                    elif (curr in greens and prev == -1.0):  # red->green
                        light_bonus -= 0.2

                    # Small bonus for stability (same light 3+ steps)
                    if len(lights_history_list) >= 3:
                        prev2 = lights_history_list[2][light_idx]
                        if curr == prev == prev2 == -1.0:
                            light_bonus += 0.07
                        if curr == prev == prev2 in greens:
                            light_bonus += 0.05

                reward += light_bonus * 0.1  # Low weight on light patterns

            # Clip total reward to reasonable range
            reward = np.clip(reward, -5.0, 5.0)

            self.reward_history.append(reward)
            return reward

        except Exception as e:
            print(f"TraCI error in get_reward: {e}")
            return -1.0  # Small penalty for errors

class PPOBuffer:
    """Buffer for storing episode data"""

    def __init__(self, size, state_dim, action_dim, device):
        self.size = size
        self.device = device

        # Store states
        self.states = torch.zeros((size, state_dim), dtype=torch.float32, device=device)
        # Store ACTUAL SAMPLED ACTIONS (not probabilities!)
        self.actions = torch.zeros((size, action_dim), dtype=torch.long, device=device)  # Changed to long for indices
        # Log probabilities of sampled actions
        self.log_probs = torch.zeros(size, dtype=torch.float32, device=device)
        # Rewards from environment
        self.rewards = torch.zeros(size, dtype=torch.float32, device=device)
        # Predicted state values from critic
        self.values = torch.zeros(size, dtype=torch.float32, device=device)
        # Episode termination flags
        self.dones = torch.zeros(size, dtype=torch.bool, device=device)

        self.ptr = 0
        self.full = False

    def store(self, state, action_indices, log_prob, reward, value, done):
        """Store a single transition with actual sampled action indices"""
        self.states[self.ptr] = torch.tensor(state, dtype=torch.float32, device=self.device)
        self.actions[self.ptr] = torch.tensor(action_indices, dtype=torch.long, device=self.device)  # Store indices!
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def get_all(self):
        """Get all stored data"""
        end_idx = self.size if self.full else self.ptr
        return (
            self.states[:end_idx],
            self.actions[:end_idx],
            self.log_probs[:end_idx],
            self.rewards[:end_idx],
            self.values[:end_idx],
            self.dones[:end_idx]
        )

    def clear(self):
        """Clear the buffer"""
        self.ptr = 0
        self.full = False


class PPOController:
    def __init__(self, state_size, action_size, device="cuda"):
        self.device = device
        self.state_size = state_size
        self.action_size = action_size

        # PPO Components
        self.actor = StringGeneratorNet(in_features=state_size, num_outputs=action_size).to(device)
        self.critic = CriticNet(in_features=state_size).to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)  # Critic can learn faster

        # PPO hyperparameters
        self.gamma = 0.99
        self.lam = 0.95
        self.clip_ratio = 0.2
        self.target_kl = 0.015
        self.policy_epochs = 10
        self.value_epochs = 10
        self.entropy_coef = 0.01  # Entropy bonus for exploration

        # PPO Buffer - action_dim is number of signal positions (not total outputs)
        # We'll store one index per signal position
        num_signals = action_size // 4  # 4 possible states per signal (G, g, r, y)
        self.buffer = PPOBuffer(size=8192, state_dim=state_size, action_dim=num_signals, device=device)
        self.num_signals = num_signals

        # Training tracking
        self.training_step = 0
        self.actor_loss_history = deque(maxlen=1000)
        self.critic_loss_history = deque(maxlen=1000)
        self.entropy_history = deque(maxlen=1000)

    def get_action_and_value(self, state, junction):
        """Get action using PPO policy and value estimate"""
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Get action logits from actor
            action_logits = self.actor(state_tensor)

            # Get value estimate from critic
            value = self.critic(state_tensor).squeeze()

            # Reshape logits: [batch, num_signals * 4] -> [batch, num_signals, 4]
            action_logits = action_logits.view(-1, self.num_signals, 4)

            # Sample action for each signal position independently
            action_indices = []
            log_probs = []

            for signal_idx in range(self.num_signals):
                signal_logits = action_logits[0, signal_idx, :]  # Get logits for this signal
                dist = torch.distributions.Categorical(logits=signal_logits)

                # Sample action index (0=G, 1=g, 2=r, 3=y)
                action_idx = dist.sample()
                action_indices.append(action_idx.item())
                log_probs.append(dist.log_prob(action_idx))

            # Total log probability (sum of independent choices)
            total_log_prob = torch.stack(log_probs).sum()

            # Convert action indices to signal string
            signal_string = ''.join([junction.valid_states[idx] for idx in action_indices])

            return signal_string, action_indices, total_log_prob, value

    def update_policy(self):
        """Update PPO policy using stored experiences"""
        # Get all data from buffer
        states, actions, old_log_probs, rewards, old_values, dones = self.buffer.get_all()



        if len(states) == 0:
            return

        # Compute advantages and returns using GAE
        advantages, returns = self.compute_gae(rewards, old_values, dones)

        # Normalize advantages (improves training stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Update policy (actor)
        policy_loss_total = 0
        entropy_total = 0

        for epoch in range(self.policy_epochs):
            # Get current policy predictions
            action_logits = self.actor(states)
            action_logits = action_logits.view(-1, self.num_signals, 4)

            dist = torch.distributions.Categorical(logits=action_logits)

            entropy = dist.entropy().sum(dim=1).mean()
            # Calculate new log probabilities for the actions that were taken

            new_log_probs = dist.log_prob(actions).sum(dim=1)

            # new_log_probs = []
            # entropies = []
            #
            # for i in range(len(states)):
            #     log_prob_sum = 0
            #     entropy_sum = 0
            #
            #     for signal_idx in range(self.num_signals):
            #         signal_logits = action_logits[i, signal_idx, :]
            #         dist = torch.distributions.Categorical(logits=signal_logits)
            #
            #         # Get log prob of the action that was actually taken
            #         action_taken = actions[i, signal_idx]
            #         log_prob_sum += dist.log_prob(action_taken)
            #         entropy_sum += dist.entropy()
            #
            #     new_log_probs.append(log_prob_sum)
            #     entropies.append(entropy_sum)
            #
            # new_log_probs = torch.stack(new_log_probs)
            # entropy = torch.stack(entropies).mean()

            # Calculate policy ratio
            # print(old_log_probs.size())
            # print(new_log_probs.size())
            ratio = torch.exp(new_log_probs - old_log_probs)

            # PPO clipped objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages

            # Actor loss = -min(surr1, surr2) - entropy_bonus
            actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

            # Update actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

            policy_loss_total += actor_loss.item()
            entropy_total += entropy.item()

            # Check KL divergence for early stopping
            with torch.no_grad():
                kl = (old_log_probs - new_log_probs).mean()
                if kl > self.target_kl:
                    print(f"  Early stopping at epoch {epoch} due to KL={kl:.4f}")
                    break

        # Update critic (value function)
        value_loss_total = 0

        for epoch in range(self.value_epochs):
            # Get current value predictions
            current_values = self.critic(states).squeeze()

            # Value loss (MSE between predicted and actual returns)
            critic_loss = F.mse_loss(current_values, returns)

            # Update critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            value_loss_total += critic_loss.item()

        # Track losses
        avg_actor_loss = policy_loss_total / self.policy_epochs
        avg_critic_loss = value_loss_total / self.value_epochs
        avg_entropy = entropy_total / self.policy_epochs

        self.actor_loss_history.append(avg_actor_loss)
        self.critic_loss_history.append(avg_critic_loss)
        self.entropy_history.append(avg_entropy)
        self.training_step += 1

        # Print training info
        if self.training_step % 10 == 0:
            recent_actor_loss = np.mean(list(self.actor_loss_history)[-10:])
            recent_critic_loss = np.mean(list(self.critic_loss_history)[-10:])
            recent_entropy = np.mean(list(self.entropy_history)[-10:])

            print(f"\n{'=' * 50}")
            print(f"Training step {self.training_step}")
            print(f"  Actor Loss: {recent_actor_loss:.4f}")
            print(f"  Critic Loss: {recent_critic_loss:.4f}")
            print(f"  Entropy: {recent_entropy:.4f}")
            print(f"  Buffer Usage: {len(states)}/2048")
            print(f"{'=' * 50}\n")

        # Clear buffer
        self.buffer.clear()

    def compute_gae(self, rewards, values, dones):
        """
        Compute Generalized Advantage Estimation

        This is where the CRITIC is crucial!
        - advantages tell us how much better an action was than expected
        - returns are the actual discounted rewards to train the critic
        """
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        gae = 0
        next_value = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t].float()
                next_value = 0
            else:
                next_non_terminal = 1.0 - dones[t + 1].float()
                next_value = values[t + 1]

            # TD error: reward + discounted next value - current value estimate
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]

            # GAE accumulation
            gae = delta + self.gamma * self.lam * next_non_terminal * gae
            advantages[t] = gae

            # Returns = advantages + baseline (value estimate)
            returns[t] = advantages[t] + values[t]

        return advantages, returns


def finding_files(folder_path="C:/Users/mateu/PycharmProjects/RL_sumo/training_scenarios"):
    # Wyszukiwanie wszystkich plików .sumocfg
    cfg_files = glob.glob(os.path.join(folder_path, '*.sumocfg'))
    for cfg_file in cfg_files:
        print(f"Otwieram plik: {cfg_file}")

    return cfg_files


def finding_files2():
    """Find all .sumocfg files from different difficulty folders"""
    folders = {
        "0cars" : "C:/Users/mateu/Sumo/0cars",
        "0cars2" : "C:/Users/mateu/Sumo/0cars2",
        "1car0" : "C:/Users/mateu/Sumo/1car0",
        "1car1" : "C:/Users/mateu/Sumo/1car1",
        "1car2" : "C:/Users/mateu/Sumo/1car2",
        "Easy": "C:/Users/mateu/Sumo/Easy",
        "Quiet_easy": "C:/Users/mateu/Sumo/Quiet_easy",
        "easy_count_30": "C:/Users/mateu/Sumo/easy_count_30",
        "Medium": "C:/Users/mateu/Sumo/Medium",
        "medium_count_50": "C:/Users/mateu/Sumo/medium_count_50",
        "Hard": "C:/Users/mateu/Sumo/Hard",
        "hard_count_100": "C:/Users/mateu/Sumo/hard_count_100"
    }

    cfg_files = []

    for name, folder_path in folders.items():
        if not os.path.exists(folder_path):
            print(f"WARNING: Folder does not exist: {folder_path}")
            continue

        files = glob.glob(os.path.join(folder_path, '*.sumocfg'))

        if files:
            cfg_file = files[0]  # Take first file
            cfg_files.append(cfg_file)  # Append STRING not LIST
            print(f"Found [{name}]: {cfg_file}")

    return cfg_files


def save_model(actor, critic, episode, path="models2"):
    """Save model with global episode number"""
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, f"ppo_checkpoint_episode{episode}.pth")
    torch.save({
        'episode': episode,
        'actor': actor.state_dict(),
        'critic': critic.state_dict(),
    }, filepath)
    print(f"[SAVING] Model saved at episode {episode}")


def load_latest_model(actor, critic, path="models2"):
    """Load the latest model and return the next episode number"""
    checkpoints = glob.glob(os.path.join(path, "ppo_checkpoint_episode*.pth"))

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from episode 0")
        return 0

    # Extract episode numbers from filenames
    def extract_episode(filename):
        try:
            # Extract number from "ppo_checkpoint_episode{X}.pth"
            basename = os.path.basename(filename)
            episode_str = basename.replace("ppo_checkpoint_episode", "").replace(".pth", "")
            return int(episode_str)
        except:
            return -1

    # Find checkpoint with highest episode number
    latest_checkpoint = max(checkpoints, key=extract_episode)
    checkpoint = torch.load(latest_checkpoint, map_location='cpu')

    actor.load_state_dict(checkpoint['actor'])
    critic.load_state_dict(checkpoint['critic'])

    loaded_episode = checkpoint['episode']
    print(f"[LOADING] Loaded checkpoint from episode {loaded_episode}")
    print(f"[LOADED] File: {latest_checkpoint}")

    # Return next episode number to continue training
    return loaded_episode + 1


# Modified main loop to use corrected buffer storage
def ppo_main_loop(cfg_files, f_id, episodes, junction=None, agent=None, use_gui=False, start_episode=0):
    """Main training loop with proper critic usage"""
    training_memory = []

    for local_episode in range(episodes):
        global_episode = start_episode + local_episode
        print(f"\n=== Global Episode {global_episode} (Local {local_episode}/{episodes}) ===")

        try:
            print(cfg_files[f_id])
            start_sumo(gui=use_gui, sumo_cfg_=cfg_files[f_id])

            if junction is None:
                junction_ids = traci.trafficlight.getIDList()
                if not junction_ids:
                    print("No traffic lights found!")
                    traci.close()
                    continue

                junction = Junction(junction_id=junction_ids[0])
                print(f"Junction {junction_ids[0]}")

                state_size = len(junction.lanes) * 2 + junction.num_signals
                action_size = junction.get_num_actions()

                agent = PPOController(state_size=state_size, action_size=action_size)

                if start_episode == 0:
                    loaded_episode = load_latest_model(agent.actor, agent.critic)
                    if loaded_episode > 0:
                        global_episode = loaded_episode + local_episode
                        print(f"Adjusted global episode to {global_episode}")

            if global_episode > 0 and global_episode % 5 == 0:
                save_model(agent.actor, agent.critic, global_episode)

            total_reward = 0
            episode_memory = []
            episode_mean_reward = []
            episode_count_actions = []
            episode_rewards = []
            episode_actions = []

            for step in range(3600):
                try:
                    if not traci.isLoaded():
                        break

                    traci.simulationStep()

                    if traci.simulation.getMinExpectedNumber() <= 0:
                        break

                    state = junction.get_state()

                    # Get action AND value estimate
                    signal_string, action_indices, log_prob, value = agent.get_action_and_value(state, junction)

                    success = junction.apply_signal_string(signal_string)
                    if not success:
                        break

                    reward = junction.get_reward()
                    total_reward += reward

                    episode_actions.append(signal_string)
                    episode_rewards.append(reward)

                    if step % 200 == 0:
                        mean_reward = np.mean(episode_rewards)
                        episode_mean_reward.append(mean_reward)
                        Gs = sum([s.count('G') for s in episode_actions])
                        gs = sum([s.count('g') for s in episode_actions])
                        ys = sum([s.count('y') for s in episode_actions])
                        rs = sum([s.count('r') for s in episode_actions])
                        episode_count_actions.append([Gs, gs, ys, rs])

                        episode_rewards = []
                        episode_actions = []
                        print(f"Step {step}: Reward: {reward:.2f}, Value Est: {value:.2f}, Signal: {signal_string}")

                    done = (step >= 3599)

                    # Store action INDICES (not probabilities!)
                    agent.buffer.store(state, action_indices, log_prob, reward, value, done)

                    if agent.buffer.full:
                        print("Buffer full - updating policy...")
                        agent.update_policy()

                except IndexError:
                    pass
                except Exception as e:
                    print(f"Error during simulation step {step}: {e}")
                    break

            if not agent.buffer.full and agent.buffer.ptr > 0:
                print("Episode ended - final policy update...")
                agent.update_policy()

            avg_reward = np.mean(episode_rewards) if episode_rewards else 0
            print(f"\nGlobal Episode {global_episode} finished:")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Average reward per step: {avg_reward:.4f}")

            episode_memory.append([
                episode_count_actions, episode_mean_reward, total_reward,
                cfg_files[f_id], avg_reward, global_episode
            ])
            training_memory.append(episode_memory)

        except Exception as e:
            print(f"Error in episode {global_episode}: {e}")
        finally:
            try:
                if traci.isLoaded():
                    traci.close()
            except:
                pass

    next_episode = start_episode + episodes
    return junction, agent, training_memory, next_episode

def save_training_to_csv(training_memory, filename="training_log.csv"):
    """Save training data with global episode numbers"""
    header = ["global_episode", "total_reward", "avg_reward", "cfg_file", "mean_rewards", "action_counts"]
    file_exists = os.path.exists(filename)

    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(header)

        for episode_memory in training_memory:
            for data in episode_memory:
                episode_count_actions, episode_mean_reward, total_reward, cfg_file, avg_reward, global_episode = data
                writer.writerow([
                    global_episode,
                    total_reward,
                    avg_reward,
                    cfg_file,
                    episode_mean_reward,
                    episode_count_actions
                ])
