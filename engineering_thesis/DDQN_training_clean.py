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
from comparison import TrafficMetricsEvaluator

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
        """Zwraca liczbę wyjść potrzebną dla sieci (bazując na grupach)"""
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

    # ... (Reszta metod jak get_reward, decode_signal_action pozostaje podobna,
    # ale pamiętaj, że decode zwraca teraz krótszy string dla grup!)

    def get_reward(self, step, last_total_waiting_time):
        """
        Funkcja nagrody
        """
        try:
            if not traci.isLoaded():
                return -1.0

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
                waiting_penalty = (last_total_waiting_time - total_waiting)/total_vehicles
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
            for light_idx in range(len(lights_history_list[0])):
                curr = lights_history_list[0][light_idx]
                prev = lights_history_list[1][light_idx]
                if prev == curr == -1.0:
                    lights_reward += 0.01
                    # print('LIGHTS REWARD')
            reward += lights_reward

            # Clip total reward to reasonable range
            reward = np.clip(reward, -5.0, 5.0)

            self.reward_history.append(reward)
            # try:
            #     if step % 200 == 0:
            #         print(f"Reward: {reward}")
            #         print(f"waiting: {waiting_penalty}")
            #         print(f"Lights: {lights_reward}")
            #         print(f"safety: {safety_reward}")
            # except Exception as e:
            #     pass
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

# Klasa kontrolująca
class DDQNController:
    def __init__(self, state_size, action_size, device="cuda", evaluation=False):
        self.device = device
        # Wielkość stanu 7 + 7 = 14
        self.state_size = state_size
        # Wielkość akcji 7 * 4 = 28
        self.action_size = action_size

        # Inicjalizacja sieci
        self.q_network = StringGeneratorNet2(in_features=state_size, num_outputs=action_size).to(device)
        self.target_network = StringGeneratorNet2(in_features=state_size, num_outputs=action_size).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Inicjalizacja optymalizatora, współczynnik uczenia
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=1e-4)

        # Hiperparametry
        self.gamma = 0.92
        if evaluation:
            self.epsilon = 0.0
            self.epsilon_min = 0.0
        else:
            self.epsilon = 1
            self.epsilon_min = 0.01
        self.epsilon_decay = 0.9999663370418587

        print(f"EPSILON: {self.epsilon}")

        self.batch_size = 512
        self.target_update_frequency = 1000

        self.replay_buffer = ReplayBuffer(capacity=100000, device=device)

        self.num_decision_groups = action_size // 4

        # Statystyki
        self.training_step = 0
        self.loss_history = deque(maxlen=1000)
        self.q_value_history = deque(maxlen=1000)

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
        # Ważne: junction.valid_states to ['G', 'g', 'r', 'y']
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
            # Wyciągamy Q-wartość dla akcji, która została faktycznie podjęta w danej grupie
            idx = action_indices[:, i]
            current_q.append(current_q_values[batch_indices, i, idx])

        # Uśredniamy stratę po wszystkich grupach (można też sumować)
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

        if self.training_step % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            print(f"[TARGET UPDATE] Updated target network at step {self.training_step}")

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # Print training info
        if self.training_step % 100 == 0:
            recent_loss = np.mean(list(self.loss_history)[-100:])
            recent_q = np.mean(list(self.q_value_history)[-100:])

            print(f"\n{'=' * 50}")
            print(f"Training step {self.training_step}")
            print(f"  Loss: {recent_loss:.4f}")
            print(f"  Avg Q-value: {recent_q:.4f}")
            print(f"  Epsilon: {self.epsilon:.4f}")
            print(f"  Buffer Size: {len(self.replay_buffer)}")
            print(f"{'=' * 50}\n")


def finding_files(folder_path="C:/Users/mateu/PycharmProjects/RL_sumo/training_scenarios"):
    # Wyszukiwanie wszystkich plików .sumocfg w wybranym folderze
    cfg_files = glob.glob(os.path.join(folder_path, '*.sumocfg'))
    for cfg_file in cfg_files:
        print(f"Otwieram plik: {cfg_file}")

    return cfg_files


def finding_files2():
    # Wyszukiwanie plików .sumocfg w podanych folderach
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
        # "70" : "C:/Users/mateu/Sumo/70",
        "80" : "Sumo/80"
        # "121" : "C:/Users/mateu/Sumo/121"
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




def save_model(q_network, target_network, episode, path="models_dqn_clean"):
    """Save DQN model with global episode number"""
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, f"dqn_clean_checkpoint_episode{episode}.pth")
    torch.save({
        'episode': episode,
        'q_network': q_network.state_dict(),
        'target_network': target_network.state_dict(),
    }, filepath)
    print(f"[SAVING] Model saved at episode {episode}")


def load_latest_model(q_network, target_network, path="models_dqn_clean"):
    """Load the latest DQN model and return the next episode number"""
    checkpoints = glob.glob(os.path.join(path, "dqn_clean_checkpoint_episode*.pth"))

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from episode 0")
        return 0

    # Extract episode numbers from filenames
    def extract_episode(filename):
        try:
            basename = os.path.basename(filename)
            episode_str = basename.replace("dqn_clean_checkpoint_episode", "").replace(".pth", "")
            return int(episode_str)
        except:
            return -1

    # Find checkpoint with highest episode number
    latest_checkpoint = max(checkpoints, key=extract_episode)
    checkpoint = torch.load(latest_checkpoint, map_location='cpu')

    q_network.load_state_dict(checkpoint['q_network'])
    target_network.load_state_dict(checkpoint['target_network'])

    loaded_episode = checkpoint['episode']
    print(f"[LOADING] Loaded checkpoint from episode {loaded_episode}")
    print(f"[LOADED] File: {latest_checkpoint}")

    # Return next episode number to continue training
    return loaded_episode + 1

def load_model(q_network, target_network, path="models_dqn_clean", episode=None):
    """
    Load a specific DQN checkpoint (selected by episode number) or the latest one.
    If episode is None → load latest checkpoint.
    """

    pattern = os.path.join(path, "dqn_clean_checkpoint_episode*.pth")
    checkpoints = glob.glob(pattern)

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from episode 0")
        return 0

    # Extract episode number from filename
    def extract_episode(filename):
        basename = os.path.basename(filename)
        try:
            return int(
                basename.replace("dqn_clean_checkpoint_episode", "").replace(".pth", "")
            )
        except:
            return -1

    # If user wants specific episode
    if episode is not None:
        requested_file = os.path.join(path, f"dqn_clean_checkpoint_episode{episode}.pth")
        if requested_file in checkpoints:
            checkpoint_path = requested_file
        else:
            print(f"[ERROR] Checkpoint for episode {episode} not found.")
            return None
    else:
        # Load latest checkpoint
        checkpoint_path = max(checkpoints, key=extract_episode)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    q_network.load_state_dict(checkpoint['q_network'])
    target_network.load_state_dict(checkpoint['target_network'])

    loaded_episode = checkpoint['episode']
    print(f"[LOADING] Loaded checkpoint from episode {loaded_episode}, clean")
    print(f"[LOADED] File: {checkpoint_path}")

    return loaded_episode + 1


def starting_training():
    junction = None
    agent = None

    # Ładowanie numeru teraźniejszego epizodu
    start_episode = 0
    if os.path.exists("models_dqn_clean"):
        # Try to load latest model to get episode number
        temp_q_network = StringGeneratorNet2(in_features=14, num_outputs=28)
        temp_target_network = StringGeneratorNet2(in_features=14, num_outputs=28)
        start_episode = load_latest_model(temp_q_network, temp_target_network)
        del temp_q_network, temp_target_network
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode

def ddqn_main_loop(junction_ids, cfg_files, f_id, episodes, junction=None, agent=None, use_gui=False, start_episode=0,
                  evaluation=False):
    # Czas co jaki agent ma dokonywać wyboru zmiany świateł
    ACTION_INTERVAL = 5

    print(f"\n{'=' * 50}")
    print(f'Epsilon: {agent.epsilon}')
    print(f"\n{'=' * 50}")
    # --- PĘTLA GŁÓWNA ---
    for local_episode in range(episodes):
        global_episode = start_episode + local_episode
        print(f"\n=== Global Episode {global_episode} ===")

        try:
            start_sumo(gui=use_gui, sumo_cfg_=cfg_files[f_id])

            # Jeżeli włączony jest tryb ewaluacji, to zbierane są metryki i EPSILON jest ustawiony na 0
            if evaluation:
                evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
                evaluator.reset()

            # Stan początkowy (lista długości: num_groups * 2)
            state = junction.get_state()

            # Miejsce na pamieć epizodu
            total_reward = 0
            episode_rewards = []
            episode_actions = []

            # Inicializacja zmiennych potrzebnych do treningu/użytkowania
            accumulated_reward = 0.0
            current_signal_string = None
            action_indices = None
            last_total_waiting_time = None

            # Pętla symulacji
            for step in range(3600):
                if not traci.isLoaded(): break
                traci.simulationStep()

                # W przypadku gdy nie miałyby dojechać żadne inne pojazdy, zatrzymuje symualcje
                if traci.simulation.getMinExpectedNumber() <= 0:
                    break

                # --- PODEJMOWANIE DECYZJI (co 5 sekund) ---
                if step % ACTION_INTERVAL == 0:

                    # 1. Zapisanie poprzedniego doświadczenia (do Experience Replay)
                    if current_signal_string is not None:
                        next_state = junction.get_state()
                        done = (step >= 3599)

                        agent.replay_buffer.push(
                            state, action_indices, accumulated_reward, next_state, done
                        )
                        # Aktualizacja sieci
                        agent.update_q_network()

                        state = next_state
                        total_reward += accumulated_reward

                    # Miejsce na skumulowaną nagrode, resetowane po dokonaniu
                    # akcji przez agenta
                    accumulated_reward = 0.0

                    # 2. Wybranie nowej akcji
                    current_signal_string, action_indices = agent.get_action(
                        state, junction, explore=not evaluation
                    )

                    success = junction.apply_signal_string(current_signal_string)
                    if not success: break

                    episode_actions.append(current_signal_string)

                # --- ZBIERANIE NAGRODY (w każdym kroku) ---
                if last_total_waiting_time is None:
                    step_reward, last_total_waiting_time = junction.get_reward(step, 0)
                else:
                    step_reward, last_total_waiting_time = junction.get_reward(step, last_total_waiting_time)

                accumulated_reward += step_reward
                episode_rewards.append(step_reward)

                # Informowanie o przebiegu uczenia co 200 kroków
                if step % 600 == 0:
                    mean_rew = np.mean(episode_rewards[-200:]) if episode_rewards else 0
                    print(
                        f"Step {step}: Avg Reward: {mean_rew:.2f}, Actions: {len(episode_actions)}, Signal: {current_signal_string}")

                # zbieranie metryk
                if evaluation:
                    evaluator.collect_step_metrics()

            # --- Koniec epizodu ---
            print(f"Episode finished. Total Reward: {total_reward:.2f}")

            # Zapisywanie modelu co 5 epizodów
            if global_episode > 0 and global_episode % 5 == 0:
                save_model(agent.q_network, agent.target_network, global_episode)

        except Exception as e:
            print(f"CRITICAL ERROR in episode {global_episode}: {e}")
        finally:
            if traci.isLoaded(): traci.close()

    # W przypadku ewaluacji zbierane są metryki
    if evaluation:
        print()
        print("=" * 50)
        print("Saving results")
        try:
            summary, df = evaluator.save_results(filename_prefix=cfg_files[f_id])
            evaluator.print_summary()
            evaluator.plot_metrics()
        except Exception as e:
            print(f"CRITICAL ERROR in evaluation: {e}")
            summary = None
            df = None
            pass
        print("=" * 50)
    try:
        return junction, agent, [], start_episode + episodes, episode_rewards, summary, df
    except:
        return junction, agent, [], start_episode + episodes, episode_rewards, None, None



def save_training_to_csv(training_memory, filename="training_log_dqn_clean.csv"):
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