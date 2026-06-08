from collections import deque
from ddqn_model import StringGeneratorNet2, start_sumo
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

        # 1. Pasy wejściowe (Incoming)
        self.lanes = list(set(traci.trafficlight.getControlledLanes(self.junction_id)))

        # 2. Pasy wyjściowe (Outgoing) - wyciągamy z linków
        # getControlledLinks zwraca listę list: [[laneIn, laneOut, viaLane], ...]
        self.links = traci.trafficlight.getControlledLinks(self.junction_id)

        self.outgoing_lanes = []
        for link_tuple in self.links:
            # Każdy link to lista [in, out, via]. Interesuje nas indeks 1 (out)
            for lane_link in link_tuple:
                if len(lane_link) >= 2:
                    out_lane = lane_link[1]
                    if out_lane:  # Czasami może być puste/None
                        self.outgoing_lanes.append(out_lane)

        # Usuwamy duplikaty pasów wyjściowych
        self.outgoing_lanes = list(set(self.outgoing_lanes))

        self.phases = self._load_phases(self.junction_id)
        self.num_phases = len(self.phases)

        print(f"Junction {self.junction_id}")
        print(f"  Incoming Lanes: {len(self.lanes)}")
        print(f"  Outgoing Lanes: {len(self.outgoing_lanes)}")

        self.current_phase_idx = 0
        self.prev_phase_idx = 0

        # Inicjalizacja świateł
        traci.trafficlight.setRedYellowGreenState(self.junction_id, self.phases[0])

    def _load_phases(self, junction_id):
        logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(junction_id)[0]
        valid_phases = []
        for p in logic.phases:
            if 'G' in p.state or 'g' in p.state:
                valid_phases.append(p.state)
        return valid_phases

    def get_state(self):
        """
        ZMIANA: Zamiast czasu oczekiwania, zwracamy znormalizowaną liczbę pojazdów (gęstość).
        MaxPressure operuje na kolejkach.
        """
        try:
            if not traci.isLoaded():
                return [0] * (len(self.lanes) + self.num_phases + 1)

            # 1. Vehicle Counts per Incoming Lane (Queue Lengths)
            vehicle_counts = []
            for lane in self.lanes:
                # getLastStepVehicleNumber jest szybsze niż pobieranie ID i liczenie len()
                count = traci.lane.getLastStepVehicleNumber(lane)
                vehicle_counts.append(float(count))

            # Standaryzacja (lub prosta normalizacja np. dzielenie przez max pojemność pasa)
            # Używamy twojej funkcji standarization
            norm_counts = standarization(vehicle_counts)

            # 2. Phase One-Hot Encoding
            phase_one_hot = [0.0] * self.num_phases
            if 0 <= self.current_phase_idx < self.num_phases:
                phase_one_hot[self.current_phase_idx] = 1.0

            changed = 1.0 if self.current_phase_idx != self.prev_phase_idx else 0.0

            full_state = norm_counts + phase_one_hot + [changed]
            return np.array(full_state)

        except Exception as e:
            print(f"Error in get_state: {e}")
            return [0] * (len(self.lanes) + self.num_phases + 1)

    def apply_phase(self, target_phase_idx):
        if not traci.isLoaded(): return False
        if target_phase_idx < 0 or target_phase_idx >= self.num_phases: return False

        if target_phase_idx == self.current_phase_idx:
            traci.trafficlight.setRedYellowGreenState(self.junction_id, self.phases[target_phase_idx])
            return True

        old_phase_string = self.phases[self.current_phase_idx]
        target_phase_string = self.phases[target_phase_idx]

        yellow_phase_chars = []
        for i in range(len(old_phase_string)):
            if (old_phase_string[i] in ['G', 'g']) and (target_phase_string[i] == 'r'):
                yellow_phase_chars.append('y')
            else:
                yellow_phase_chars.append(old_phase_string[i])

        yellow_string = "".join(yellow_phase_chars)
        traci.trafficlight.setRedYellowGreenState(self.junction_id, yellow_string)

        self.prev_phase_idx = self.current_phase_idx
        self.current_phase_idx = target_phase_idx
        return True

    def get_reward(self):
        """
        ZMIANA: Implementacja Max Pressure Penalty.
        Cel: Minimalizować ciśnienie (Pressure).
        Pressure = Suma aut na wejściu - Suma aut na wyjściu.
        """
        try:
            if not traci.isLoaded(): return -1.0

            # 1. Zliczamy auta na pasach wejściowych (Incoming)
            incoming_count = 0
            for lane in self.lanes:
                incoming_count += traci.lane.getLastStepVehicleNumber(lane)

            # 2. Zliczamy auta na pasach wyjściowych (Outgoing)
            outgoing_count = 0
            for lane in self.outgoing_lanes:
                outgoing_count += traci.lane.getLastStepVehicleNumber(lane)


            # 3. Obliczamy Pressure
            pressure = outgoing_count - incoming_count
            # 4. Normalizacja przez sumaryczną liczbę aut
            total_vehicles = incoming_count + outgoing_count

            if total_vehicles > 0:
                normalized_pressure = pressure / total_vehicles
            else:
                normalized_pressure = 0.1

            reward = 1.0 * normalized_pressure

            # Np. teleporty są bardzo złe, więc warto je zostawić
            teleports = traci.simulation.getStartingTeleportNumber()
            if teleports > 0:
                reward -= 2.0  # Duża kara za teleport (korki totalne)

            # Opcjonalnie: Bonus za stabilność (żeby nie migał światłami co sekundę)
            if self.current_phase_idx == self.prev_phase_idx:
                reward += 0.05

            # Clipping nagrody do rozsądnego zakresu
            reward = np.clip(reward, -2.0, 2.0)

            return reward

        except Exception as e:
            print(f"Error in get_reward: {e}")
            return -1.0


class ReplayBuffer:
    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)  # Action is int index
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DDQNController:
    def __init__(self, state_size, num_phases, device="cuda", evaluation=False):
        self.device = device
        self.state_size = state_size
        self.num_phases = num_phases  # Output size = liczba faz

        # Sieć neuronowa
        self.q_network = StringGeneratorNet2(in_features=state_size, num_outputs=num_phases).to(device)
        self.target_network = StringGeneratorNet2(in_features=state_size, num_outputs=num_phases).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=1e-4)
        self.loss_history = deque(maxlen=1000)

        self.gamma = 0.92
        self.batch_size = 512
        self.target_update_frequency = 1000
        self.training_step = 0

        # Epsilon settings
        if evaluation:
            self.epsilon = 0
            self.epsilon_min = 0
        else:
            self.epsilon = 1
            self.epsilon_min = 0.01
        self.epsilon_decay = 0.9999822332975443


        self.replay_buffer = ReplayBuffer(capacity=100000, device=device)

    def get_action(self, state, explore=True):
        """Zwraca INDEKS fazy (int)"""
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.num_phases - 1)

        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
            # Wybieramy indeks o najwyższej wartości Q
            action_idx = torch.argmax(q_values).item()
        return action_idx

    def update_q_network(self):
        if len(self.replay_buffer) < self.batch_size: return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Current Q
        current_q_values = self.q_network(states)
        # Wybieramy wartość Q dla podjętej akcji (gather)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q (Double DQN)
        with torch.no_grad():
            next_q_values = self.q_network(next_states)
            next_actions = torch.argmax(next_q_values, dim=1)

            target_next_q_values = self.target_network(next_states)
            target_next_q = target_next_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)

            target_q = rewards + self.gamma * target_next_q * (1 - dones)

        loss = F.mse_loss(current_q, target_q) # zastanwoić się nad cross entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        self.loss_history.append(loss.item())
        self.training_step += 1

        if self.training_step % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict()) # czy to jest poprawnie? Może to musi być w innym miejscu? Wygląda jakby kasowało

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def finding_files(folder_path="C:/Users/mateu/PycharmProjects/RL_sumo/training_scenarios"):
    cfg_files = glob.glob(os.path.join(folder_path, '*.sumocfg'))
    for cfg_file in cfg_files:
        print(f"Otwieram plik: {cfg_file}")
    return cfg_files

def finding_files2():
    """Find all .sumocfg files from different difficulty folders"""
    folders = {
        "0cars": "C:/Users/mateu/Sumo/0cars",
        "0cars2": "C:/Users/mateu/Sumo/0cars2",
        "1car0": "C:/Users/mateu/Sumo/1car0",
        "1car1": "C:/Users/mateu/Sumo/1car1",
        "1car2": "C:/Users/mateu/Sumo/1car2",
        "3cars": "C:/Users/mateu/Sumo/3cars",
        "4cars": "C:/Users/mateu/Sumo/4cars",
        "5cars": "C:/Users/mateu/Sumo/5cars",
        "5_6cars": "C:/Users/mateu/Sumo/5_6cars",
        "6cars": "C:/Users/mateu/Sumo/6cars",
        "6_5cars": "C:/Users/mateu/Sumo/6_5cars",
        "7cars": "C:/Users/mateu/Sumo/7cars",
        "8cars": "C:/Users/mateu/Sumo/8cars",
        "9cars": "C:/Users/mateu/Sumo/9cars",
        "10cars": "C:/Users/mateu/Sumo/10cars",
        "12cars": "C:/Users/mateu/Sumo/12cars",
        "Easy": "C:/Users/mateu/Sumo/Easy",
        "Quiet_easy": "C:/Users/mateu/Sumo/Quiet_easy",
        "easy_count_30": "C:/Users/mateu/Sumo/easy_count_30",
        "Medium": "C:/Users/mateu/Sumo/Medium",
        "medium_count_50": "C:/Users/mateu/Sumo/medium_count_50",
        "Hard": "C:/Users/mateu/Sumo/Hard",
        "hard_count_100": "C:/Users/mateu/Sumo/hard_count_100",
        # "70" : "C:/Users/mateu/Sumo/70",
        "80" : "C:/Users/mateu/Sumo/80"
        # "121" : "C:/Users/mateu/Sumo/121"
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

def save_model(q_network, target_network, episode, path="models_dqn_phases_clean"):
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, f"dqn_phase_checkpoint_episode{episode}.pth")
    torch.save({
        'episode': episode,
        'q_network': q_network.state_dict(),
        'target_network': target_network.state_dict(),
    }, filepath)
    print(f"[SAVING] Model saved at episode {episode}")

def load_latest_model(q_network, target_network, path="models_dqn_phases_clean"):
    checkpoints = glob.glob(os.path.join(path, "dqn_phase_checkpoint_episode*.pth"))
    if not checkpoints: return 0

    latest = max(checkpoints,
                 key=lambda x: int(os.path.basename(x).replace("dqn_phase_checkpoint_episode", "").replace(".pth", "")))
    checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
    q_network.load_state_dict(checkpoint['q_network'])
    target_network.load_state_dict(checkpoint['target_network'])
    print(f"[LOADED] Episode {checkpoint['episode']}, phase")
    return checkpoint['episode'] + 1

def load_model(q_network, target_network, path="models_dqn_phases_clean", episode=None):
    pattern = os.path.join(path, "dqn_phase_checkpoint_episode*.pth")
    checkpoints = glob.glob(pattern)

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from episode 0")
        return 0

    # Extract episode number from filename
    def extract_episode(filename):
        basename = os.path.basename(filename)
        try:
            return int(
                basename.replace("dqn_phase_checkpoint_episode", "").replace(".pth", "")
            )
        except:
            return -1

    # If user wants specific episode
    if episode is not None:
        requested_file = os.path.join(path, f"dqn_phase_checkpoint_episode{episode}.pth")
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
    print(f"[LOADING] Loaded checkpoint from episode {loaded_episode}")
    print(f"[LOADED] File: {checkpoint_path}")

    return loaded_episode + 1


def starting_training():
    junction = None
    agent = None

    # Ładowanie numeru teraźniejszego epizodu
    start_episode = 0
    if os.path.exists("models_dqn_phases"):
        # Try to load latest model to get episode number
        temp_q_network = StringGeneratorNet2(in_features=16, num_outputs=8)
        temp_target_network = StringGeneratorNet2(in_features=16, num_outputs=8)
        start_episode = load_latest_model(temp_q_network, temp_target_network)
        del temp_q_network, temp_target_network
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode


# --- MAIN LOOP ---
def ddqn_main_loop(junction_ids, cfg_files, f_id, episodes, junction=None, agent=None, use_gui=False, start_episode=0,
                  evaluation=False):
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


            if evaluation:
                evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
                evaluator.reset()

            # Re-init junction
            state = junction.get_state()

            total_reward = 0
            accumulated_reward = 0.0
            episode_rewards = []
            last_total_waiting = 0
            current_action = 0  # Phase index

            for step in range(3600):
                if not traci.isLoaded(): break
                traci.simulationStep()

                if step % ACTION_INTERVAL == 0:
                    # 1. Store previous experience
                    if step > 0:
                        next_state = junction.get_state()
                        done = (step >= 3599)
                        agent.replay_buffer.push(state, current_action, accumulated_reward, next_state, done)
                        agent.update_q_network()

                        state = next_state
                        total_reward += accumulated_reward
                        accumulated_reward = 0.0

                    # 2. Get New Action
                    current_action = agent.get_action(state, explore=not evaluation)

                    # 3. Apply Phase
                    junction.apply_phase(current_action)

                # --- REWARD (każdy krok) ---
                # step_reward, last_total_waiting = junction.get_reward(last_total_waiting)
                step_reward = junction.get_reward()
                accumulated_reward += step_reward
                episode_rewards.append(step_reward)

                if evaluation:
                    step_metrics = evaluator.collect_step_metrics()


                if step % 200 == 0:
                    mean_r = np.mean(episode_rewards[-200:]) if episode_rewards else 0
                    print(f"Step {step}: Avg Rew: {mean_r:.2f}, Phase: {current_action}, Eps: {agent.epsilon:.2f}")

            # Save Model
            if global_episode > 0 and global_episode % 5 == 0:
                save_model(agent.q_network, agent.target_network, global_episode)

            print(f"Episode Finished. Total Reward: {total_reward:.2f}")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            if traci.isLoaded(): traci.close()
    if evaluation:
        print()
        print("=" * 50)
        print("Saving results")
        try:
            summary, df = evaluator.save_results(filename_prefix=cfg_files[f_id])
        except Exception as e:
            pass
    try:
        return junction, agent, [], start_episode + episodes, episode_rewards, summary, df
    except:
        return junction, agent, [], start_episode + episodes, episode_rewards, None, None


def save_training_to_csv(training_memory, filename="training_log_dqn_phases_clean.csv"):
    """Save training data"""
    header = ["global_episode", "total_reward", "avg_reward", "cfg_file", "phase_changes", "phase_usage",
              "num_decisions"]
    file_exists = os.path.exists(filename)

    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(header)

        for episode_memory in training_memory:
            for data in episode_memory:
                phase_counts, avg_reward, total_reward, cfg_file, phase_changes, global_episode, num_decisions = data
                writer.writerow([
                    global_episode,
                    total_reward,
                    avg_reward,
                    cfg_file,
                    phase_changes,
                    phase_counts,
                    num_decisions
                ])