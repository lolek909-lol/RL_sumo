from collections import deque
from ddqn_model import CriticNet, StringGeneratorNet2, start_sumo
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
import random
from comparison_multijunction import TrafficMetricsEvaluator

from collections import deque
import traci
import numpy as np


def standarization(listt):
    avg = np.mean(listt)
    std = np.std(listt)
    if std == 0:
        return [0.0] * len(listt)
    standarized = (listt - avg) / std
    return standarized.tolist()


class Junction:
    def __init__(self, junction_id):
        self.junction_id = junction_id

        # Pobieramy surowe dane z SUMO (z duplikatami)
        raw_lanes = traci.trafficlight.getControlledLanes(self.junction_id)
        self.num_raw_signals = len(raw_lanes)  # To jest potrzebne dla SUMO (np. 15)

        self.lanes = traci.trafficlight.getControlledLanes(self.junction_id)
        # === GRUPOWANIE SYGNAŁÓW ===
        # Tworzymy mapę: Unikalny Pas -> Lista indeksów w stringu sterującym
        self.lane_groups = {}
        self.unique_lanes = []

        for idx, lane_id in enumerate(raw_lanes):
            if lane_id not in self.lane_groups:
                self.lane_groups[lane_id] = []
                self.unique_lanes.append(lane_id)  # Zachowujemy kolejność
            self.lane_groups[lane_id].append(idx)

        self.num_action_groups = len(self.unique_lanes)  # To jest wymiar dla Agenta (np. 8)

        print(f"Skrzyżowanie {self.junction_id}")
        print(f"  Surowe sygnały (SUMO): {self.num_raw_signals}")
        print(f"  Zgrupowane akcje (Agent): {self.num_action_groups}")
        print(f"  Unikalne pasy: {self.unique_lanes}")

        self.valid_states = ['G', 'g', 'r', 'y']

        # Historia dla sieci neuronowej (oparta na GRUPACH, nie surowych sygnałach)
        self.state_history = deque(maxlen=20)
        self.lights_history = deque(maxlen=20)

        # Inicjalizacja stanu świateł (długość zgodna z grupami)
        self.current_group_signal_string = 'r' * self.num_action_groups
        # Rzeczywisty string dla SUMO (długość zgodna z raw signals)
        self.current_sumo_string = 'r' * self.num_raw_signals

        self.reward_history = deque(maxlen=100)
        self.last_total_waiting = 0  # Do obliczania delty w nagrodzie

    def encode_signal_char(self, char):
        encoding = {'G': 1.0, 'g': 0.8, 'y': 0.0, 'r': -1.0}
        return encoding.get(char, 0.0)

    def get_num_actions(self):
        """Zwraca liczbę wyjść potrzebą dla sieci (bazując na grupach)"""
        # Dla każdej grupy (unikalnego pasa) mamy 4 możliwe stany
        return self.num_action_groups * len(self.valid_states)

    def get_state(self):
        """Generuje stan oparty na UNIKALNYCH pasach + stan świateł grup"""
        try:
            if not traci.isLoaded():
                return [0] * (self.num_action_groups * 2)  # Zabezpieczenie

            # 1. Dane o ruchu tylko dla unikalnych pasów
            waiting_times = []

            # Iterujemy po unikalnych pasach (grupach), a nie po wszystkich indeksach
            for lane in self.unique_lanes:
                vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane)
                if vehicles_on_lane:
                    # Suma jest lepsza niż średnia dla wykrywania "ciężkości" korka
                    lane_waiting = sum(traci.vehicle.getWaitingTime(veh_id) for veh_id in vehicles_on_lane)
                    waiting_times.append(float(lane_waiting))
                else:
                    waiting_times.append(0.0)

            # Standaryzacja wejścia
            # WAŻNE: To jest wektor o długości `num_action_groups`
            norm_waiting_times = standarization(waiting_times)

            # 2. Informacja o aktualnych światłach (też skrócona do grup)
            signal_encoded = [self.encode_signal_char(c) for c in self.current_group_signal_string]
            self.lights_history.appendleft(signal_encoded)

            # Łączymy w jeden wektor stanu
            full_state = norm_waiting_times + signal_encoded

            return np.array(full_state)

        except Exception as e:
            print(f"Error in get_state: {e}")
            return [0] * (self.num_action_groups * 2)

    def apply_signal_string(self, group_signal_string):
        """
        Przyjmuje string decyzyjny dla GRUP (7 znaków)
        Konwertuje go na string dla SUMO (15 znaków)
        """
        try:
            if not traci.isLoaded(): return False

            # 1. Egzekwowanie żółtego światła (na poziomie grup)
            enforced_group_signal = self._enforce_yellow_transition(group_signal_string)
            self.current_group_signal_string = enforced_group_signal

            # 2. Rozpakowanie decyzji grup na indeksy SUMO
            # Tworzymy listę znaków o długości raw_signals (np. 15)
            final_sumo_chars = ['r'] * self.num_raw_signals

            # Mapujemy: Decyzja dla grupy X idzie do wszystkich indeksów należących do grupy X
            for group_idx, lane_id in enumerate(self.unique_lanes):
                decision_char = enforced_group_signal[group_idx]
                indices = self.lane_groups[lane_id]

                for idx in indices:
                    final_sumo_chars[idx] = decision_char

            final_sumo_string = "".join(final_sumo_chars)
            self.current_sumo_string = final_sumo_string

            # 3. Wysłanie do SUMO
            traci.trafficlight.setRedYellowGreenState(self.junction_id, final_sumo_string)
            return True

        except Exception as e:
            print(f"Error applying signal: {e}")
            return False

    def _enforce_yellow_transition(self, desired_group_signal):
        """Logika żółtego światła działająca na stringu GRUP"""
        enforced = list(desired_group_signal)
        # Porównujemy z poprzednim stanem GRUP
        prev = self.current_group_signal_string

        for i in range(len(enforced)):
            current_light = prev[i]
            desired_light = enforced[i]

            if current_light in ['G', 'g'] and desired_light == 'r':
                enforced[i] = 'y'

        return ''.join(enforced)

    def get_reward(self, step, last_total_waiting_time):
        """
        Funkcja nagrody
        """
        try:
            if not traci.isLoaded():
                return -1.0, 0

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
                # 2. Waiting time penalty (normalized)
                waiting_penalty = (last_total_waiting_time - total_waiting) / total_vehicles
                waiting_penalty *= 0.1
                reward += waiting_penalty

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
                    if acc < -0.95 * max_decel:
                        harsh_brakes += 1
                except:
                    continue

            safety_reward = 0
            # Moderate penalty per harsh brake
            if harsh_brakes > 0:
                safety_reward -= harsh_brakes * 0.1

            # === TELEPORTS (MODERATE PENALTY) ===
            teleports = len(traci.simulation.getStartingTeleportIDList())
            if teleports > 0:
                safety_reward -= teleports * 5.0
            reward += safety_reward

            lights_reward = 0
            # 6. Nagroda za utrzymywanie czerwonego
            lights_history_list = list(self.lights_history)
            if len(lights_history_list) >= 2:
                for light_idx in range(len(lights_history_list[0])):
                    curr = lights_history_list[0][light_idx]
                    prev = lights_history_list[1][light_idx]
                    if prev == curr == -1.0:
                        lights_reward += 0.01
            reward += lights_reward

            # Clip total reward to reasonable range
            reward = np.clip(reward, -5.0, 5.0)

            self.reward_history.append(reward)
            return reward, total_waiting

        except Exception as e:
            print(f"TraCI error in get_reward: {e}")
            return -1.0, 0  # Small penalty for errors


class ReplayBuffer:
    """Experience replay buffer for DQN"""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action_indices, reward, next_state, done):
        """Store transition in buffer"""
        self.buffer.append((state, action_indices, reward, next_state, done))

    def sample(self, batch_size):
        """Sample random batch from buffer"""
        batch = random.sample(self.buffer, batch_size)

        states, action_indices, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        action_indices = torch.tensor(np.array(action_indices), dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        return states, action_indices, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DDQNController:
    def __init__(self, state_size, action_size, device="cuda", evaluation=False, global_epsilon=None,
                 global_step_counter=None):
        self.device = device
        self.state_size = state_size
        self.action_size = action_size

        # Inicjalizacja sieci
        self.q_network = StringGeneratorNet2(in_features=state_size, num_outputs=action_size).to(device)
        self.target_network = StringGeneratorNet2(in_features=state_size, num_outputs=action_size).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Inicjalizacja optymalizatora
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=1e-4)

        # Hiperparametry
        self.gamma = 0.92

        # SHARED epsilon across all agents
        if global_epsilon is not None:
            self.global_epsilon = global_epsilon
        else:
            self.global_epsilon = {'value': 1.0 if not evaluation else 0.0}

        self.epsilon_min = 0.0 if evaluation else 0.01
        self.epsilon_decay = 0.9999663370418587

        self.batch_size = 512
        self.target_update_frequency = 1000

        self.replay_buffer = ReplayBuffer(capacity=100000, device=device)

        self.num_decision_groups = action_size // 4

        # Statystyki
        self.training_step = 0
        self.global_step_counter = global_step_counter if global_step_counter is not None else {'value': 0}
        self.loss_history = deque(maxlen=1000)
        self.q_value_history = deque(maxlen=1000)

    @property
    def epsilon(self):
        """Get current epsilon value"""
        return self.global_epsilon['value']

    def decay_epsilon(self):
        """Decay epsilon (called after each agent update)"""
        if self.global_epsilon['value'] > self.epsilon_min:
            self.global_epsilon['value'] *= self.epsilon_decay

    def get_action(self, state, junction, explore=True):
        """
        Podejmuje decyzję o akcji
        Zwraca string sygnałów interpretowalny przez SUMO
        Zwraca listę indeksów akcji dla bufora
        """
        # Ekspolaracja za pomocą strategi epislon greedy
        if explore and random.random() < self.epsilon:
            # Losowa akcja dla każdej z x grup (0-3: G, g, r, y)
            action_indices = [random.randint(0, 3) for _ in range(self.num_decision_groups)]
        else:
            # Predykcja sieci
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                # Reshape: [Batch, Grupy, 4 możliwe akcje]
                q_values = q_values.view(-1, self.num_decision_groups, 4)

                action_indices = []
                for group_idx in range(self.num_decision_groups):
                    # Wybieramy najlepszą akcję dla danej grupy
                    group_q_values = q_values[0, group_idx, :]
                    action_idx = torch.argmax(group_q_values).item()
                    action_indices.append(action_idx)

        # Konwersja indeksów na string (np. [0, 2, ...] -> "Gr...")
        signal_string = ''.join([junction.valid_states[idx] for idx in action_indices])

        return signal_string, action_indices

    def update_q_network(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        states, action_indices, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # --- Current Q ---
        current_q_values = self.q_network(states)
        current_q_values = current_q_values.view(-1, self.num_decision_groups, 4)

        batch_indices = torch.arange(self.batch_size, device=self.device)
        current_q = []
        for i in range(self.num_decision_groups):
            idx = action_indices[:, i]
            current_q.append(current_q_values[batch_indices, i, idx])

        current_q = torch.stack(current_q, dim=1).mean(dim=1)

        # --- Target Q (Double DQN) ---
        with torch.no_grad():
            next_q_values = self.q_network(next_states)
            next_q_values = next_q_values.view(-1, self.num_decision_groups, 4)

            target_next_q_values = self.target_network(next_states)
            target_next_q_values = target_next_q_values.view(-1, self.num_decision_groups, 4)

            next_actions = torch.argmax(next_q_values, dim=2)

            next_q = []
            for i in range(self.num_decision_groups):
                idx = next_actions[:, i]
                next_q.append(target_next_q_values[batch_indices, i, idx])

            next_q = torch.stack(next_q, dim=1).mean(dim=1)
            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = F.mse_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        self.loss_history.append(loss.item())
        self.q_value_history.append(current_q.mean().item())
        self.training_step += 1
        self.global_step_counter['value'] += 1

        # Update target network based on global step counter
        if self.global_step_counter['value'] % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            print(f"[TARGET UPDATE] Updated target network at global step {self.global_step_counter['value']}")

        # Decay epsilon (shared across all agents)
        self.decay_epsilon()

        # Print training info
        if self.training_step % 100 == 0:
            recent_loss = np.mean(list(self.loss_history)[-100:])
            recent_q = np.mean(list(self.q_value_history)[-100:])

            print(f"\n{'=' * 50}")
            print(f"Training step {self.training_step} (Global: {self.global_step_counter['value']})")
            print(f"  Loss: {recent_loss:.4f}")
            print(f"  Avg Q-value: {recent_q:.4f}")
            print(f"  Epsilon: {self.epsilon:.4f}")
            print(f"  Buffer Size: {len(self.replay_buffer)}")
            print(f"{'=' * 50}\n")


def finding_files(folder_path="C:/Users/mateu/PycharmProjects/RL_sumo/training_scenarios"):
    cfg_files = glob.glob(os.path.join(folder_path, '*.sumocfg'))
    for cfg_file in cfg_files:
        print(f"Otwieram plik: {cfg_file}")
    return cfg_files


def finding_files2():
    folders = {
        "0cars": "Sumo/0cars",
        "0cars2": "umo/0cars2",
        "1car0": "Sumo/1car0",
        "1car1": "Sumo/1car1",
        "1car2": "Sumo/1car2",
        "3cars": "Sumo/3cars",
        "4cars": "Sumo/4cars",
        "5cars": "umo/5cars",
        "5_6cars": "Sumo/5_6cars",
        "6cars": "Sumo/6cars",
        "6_5cars": "Sumo/6_5cars",
        "7cars": "Sumo/7cars",
        "8cars": "Sumo/8cars",
        "9cars": "Sumo/9cars",
        "10cars": "Sumo/10cars",
        "12cars": "Sumo/12cars",
        "Easy": "Sumo/Easy",
        "Quiet_easy": "Sumo/Quiet_easy",
        "easy_count_30": "Sumo/easy_count_30",
        "Medium": "Sumo/Medium",
        "medium_count_50": "Sumo/medium_count_50",
        "Hard": "Sumo/Hard",
        "hard_count_100": "Sumo/hard_count_100",
        "80": "Sumo/80"
    }

    cfg_files = []

    for name, folder_path in folders.items():
        if not os.path.exists(folder_path):
            print(f"WARNING: Folder does not exist: {folder_path}")
            continue

        files = glob.glob(os.path.join(folder_path, '*.sumocfg'))

        if files:
            cfg_file = files[0]
            cfg_files.append(cfg_file)
            print(f"Found [{name}]: {cfg_file}")

    return cfg_files


def save_model(agents_dict, episode, path="models_dqn_clean_multi"):
    """Save all agents' models with global episode number"""
    os.makedirs(path, exist_ok=True)

    checkpoint = {
        'episode': episode,
        'agents': {}
    }

    for junction_id, agent in agents_dict.items():
        checkpoint['agents'][junction_id] = {
            'q_network': agent.q_network.state_dict(),
            'target_network': agent.target_network.state_dict(),
        }

    # Save epsilon value
    if agents_dict:
        first_agent = next(iter(agents_dict.values()))
        checkpoint['epsilon'] = first_agent.epsilon
        checkpoint['global_step_counter'] = first_agent.global_step_counter['value']

    filepath = os.path.join(path, f"dqn_clean_multi_checkpoint_episode{episode}.pth")
    torch.save(checkpoint, filepath)
    print(f"[SAVING] Multi-agent model saved at episode {episode}")


def load_latest_model(agents_dict, path="models_dqn_clean_multi"):
    """Load the latest multi-agent model and return the next episode number"""
    checkpoints = glob.glob(os.path.join(path, "dqn_clean_multi_checkpoint_episode*.pth"))

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from episode 0")
        return 0

    def extract_episode(filename):
        try:
            basename = os.path.basename(filename)
            episode_str = basename.replace("dqn_clean_multi_checkpoint_episode", "").replace(".pth", "")
            return int(episode_str)
        except:
            return -1

    latest_checkpoint = max(checkpoints, key=extract_episode)
    checkpoint = torch.load(latest_checkpoint, map_location='cpu')

    # Load each agent's networks
    for junction_id, agent in agents_dict.items():
        if junction_id in checkpoint['agents']:
            agent.q_network.load_state_dict(checkpoint['agents'][junction_id]['q_network'])
            agent.target_network.load_state_dict(checkpoint['agents'][junction_id]['target_network'])
            print(f"[LOADING] Loaded agent for junction {junction_id}")

    # Restore epsilon
    if 'epsilon' in checkpoint and agents_dict:
        first_agent = next(iter(agents_dict.values()))
        first_agent.global_epsilon['value'] = checkpoint['epsilon']
        print(f"[LOADING] Restored epsilon to {checkpoint['epsilon']}")

    # Restore global step counter
    if 'global_step_counter' in checkpoint and agents_dict:
        first_agent = next(iter(agents_dict.values()))
        first_agent.global_step_counter['value'] = checkpoint['global_step_counter']
        print(f"[LOADING] Restored global step counter to {checkpoint['global_step_counter']}")

    loaded_episode = checkpoint['episode']
    print(f"[LOADING] Loaded checkpoint from episode {loaded_episode}")
    print(f"[LOADED] File: {latest_checkpoint}")

    return loaded_episode + 1


def starting_training():
    """Initialize shared resources for multi-agent training"""
    # Shared epsilon and step counter across all agents
    global_epsilon = {'value': 1.0}
    global_step_counter = {'value': 0}

    # Try to load from checkpoint to restore epsilon
    start_episode = 0
    if os.path.exists("models_dqn_clean_multi"):
        checkpoints = glob.glob(os.path.join("models_dqn_clean_multi", "dqn_clean_multi_checkpoint_episode*.pth"))
        if checkpoints:
            def extract_episode(filename):
                try:
                    basename = os.path.basename(filename)
                    episode_str = basename.replace("dqn_clean_multi_checkpoint_episode", "").replace(".pth", "")
                    return int(episode_str)
                except:
                    return -1

            latest_checkpoint = max(checkpoints, key=extract_episode)
            checkpoint = torch.load(latest_checkpoint, map_location='cpu')
            start_episode = checkpoint['episode'] + 1

            if 'epsilon' in checkpoint:
                global_epsilon['value'] = checkpoint['epsilon']
            if 'global_step_counter' in checkpoint:
                global_step_counter['value'] = checkpoint['global_step_counter']

            print(f"\n{'=' * 50}")
            print(f"STARTING TRAINING FROM EPISODE {start_episode}")
            print(f"Restored epsilon: {global_epsilon['value']}")
            print(f"Restored global step counter: {global_step_counter['value']}")
            print(f"{'=' * 50}\n")

    return global_epsilon, global_step_counter, start_episode


def ddqn_main_loop(junction_ids, cfg_files, f_id, episodes, junctions_dict=None, agents_dict=None,
                   use_gui=False, start_episode=0, evaluation=False, global_epsilon=None, global_step_counter=None):
    """
    Multi-agent training loop where each junction has its own agent
    """
    ACTION_INTERVAL = 5

    print(f"\n{'=' * 50}")
    if agents_dict:
        first_agent = next(iter(agents_dict.values()))
        print(f'Epsilon: {first_agent.epsilon}')
    print(f"Number of junctions: {len(junction_ids)}")
    print(f"{'=' * 50}\n")

    # Track episode rewards for all junctions
    all_episode_rewards = {jid: [] for jid in junction_ids}

    for local_episode in range(episodes):
        global_episode = start_episode + local_episode
        print(f"\n=== Global Episode {global_episode} ===")

        try:
            start_sumo(gui=use_gui, sumo_cfg_=cfg_files[f_id])

            if evaluation:
                evaluators = {jid: TrafficMetricsEvaluator(junction_id=jid) for jid in junction_ids}
                for evaluator in evaluators.values():
                    evaluator.reset()

            # Initialize state for each junction
            states = {}
            for jid in junction_ids:
                states[jid] = junctions_dict[jid].get_state()

            # Track per-junction data
            total_rewards = {jid: 0 for jid in junction_ids}
            episode_rewards = {jid: [] for jid in junction_ids}
            episode_actions = {jid: [] for jid in junction_ids}
            accumulated_rewards = {jid: 0.0 for jid in junction_ids}
            current_signal_strings = {jid: None for jid in junction_ids}
            action_indices_dict = {jid: None for jid in junction_ids}
            last_total_waiting_times = {jid: None for jid in junction_ids}

            # Simulation loop
            for step in range(3600):
                if not traci.isLoaded():
                    break
                traci.simulationStep()

                if traci.simulation.getMinExpectedNumber() <= 0:
                    break

                # --- DECISION MAKING (every 5 seconds) ---
                if step % ACTION_INTERVAL == 0:
                    for jid in junction_ids:
                        junction = junctions_dict[jid]
                        agent = agents_dict[jid]

                        # Save previous experience
                        if current_signal_strings[jid] is not None:
                            next_state = junction.get_state()
                            done = (step >= 3599)

                            agent.replay_buffer.push(
                                states[jid],
                                action_indices_dict[jid],
                                accumulated_rewards[jid],
                                next_state,
                                done
                            )

                            # Update Q-network
                            agent.update_q_network()

                            states[jid] = next_state
                            total_rewards[jid] += accumulated_rewards[jid]

                        accumulated_rewards[jid] = 0.0

                        # Choose new action
                        signal_string, action_indices = agent.get_action(
                            states[jid], junction, explore=not evaluation
                        )

                        success = junction.apply_signal_string(signal_string)
                        if not success:
                            break

                        current_signal_strings[jid] = signal_string
                        action_indices_dict[jid] = action_indices
                        episode_actions[jid].append(signal_string)

                # --- COLLECT REWARDS (every step) ---
                for jid in junction_ids:
                    junction = junctions_dict[jid]

                    if last_total_waiting_times[jid] is None:
                        step_reward, last_total_waiting_times[jid] = junction.get_reward(step, 0)
                    else:
                        step_reward, last_total_waiting_times[jid] = junction.get_reward(step,
                                                                                         last_total_waiting_times[jid])

                    accumulated_rewards[jid] += step_reward
                    episode_rewards[jid].append(step_reward)

                # Print progress
                if step % 600 == 0:
                    print(f"\n--- Step {step} ---")
                    for jid in junction_ids:
                        mean_rew = np.mean(episode_rewards[jid][-200:]) if episode_rewards[jid] else 0
                        print(f"Junction {jid}: Avg Reward: {mean_rew:.2f}, Signal: {current_signal_strings[jid]}")

                # Collect metrics
                if evaluation:
                    for jid in junction_ids:
                        evaluators[jid].collect_step_metrics()

            # --- End of episode ---
            print(f"\n{'=' * 50}")
            print(f"Episode {global_episode} finished")
            for jid in junction_ids:
                print(f"Junction {jid} Total Reward: {total_rewards[jid]:.2f}")
                all_episode_rewards[jid].append(episode_rewards[jid])
            print(f"{'=' * 50}\n")

            # Save model every 5 episodes
            if global_episode > 0 and global_episode % 5 == 0:
                save_model(agents_dict, global_episode)

        except Exception as e:
            print(f"CRITICAL ERROR in episode {global_episode}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if traci.isLoaded():
                traci.close()

    # Evaluation results
    summary_list = []
    df_list = []
    if evaluation:
        print("\n" + "=" * 50)
        print("Saving evaluation results")
        for jid in junction_ids:
            try:
                summary, df = evaluators[jid].save_results(filename_prefix=f"{cfg_files[f_id]}_{jid}")
                evaluators[jid].print_summary()
                evaluators[jid].plot_metrics()
                summary_list.append(summary)
                df_list.append(df)
            except Exception as e:
                print(f"ERROR in evaluation for junction {jid}: {e}")
                summary_list.append(None)
                df_list.append(None)
        print("=" * 50)

    return (junctions_dict, agents_dict, [], start_episode + episodes,
            all_episode_rewards, summary_list if summary_list else None,
            df_list if df_list else None)


def save_training_to_csv(training_memory, filename="training_log_dqn_clean_multi.csv"):
    """Save training data with global episode numbers"""
    header = ["global_episode", "total_reward", "avg_reward", "cfg_file", "mean_rewards", "action_counts",
              "junction_id"]
    file_exists = os.path.exists(filename)

    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(header)

        for episode_memory in training_memory:
            for data in episode_memory:
                # Adjust based on your actual data structure
                if len(data) == 7:
                    episode_count_actions, episode_mean_reward, total_reward, cfg_file, avg_reward, global_episode, junction_id = data
                    writer.writerow([
                        global_episode,
                        total_reward,
                        avg_reward,
                        cfg_file,
                        episode_mean_reward,
                        episode_count_actions,
                        junction_id
                    ])