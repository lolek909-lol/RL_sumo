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
        *** FUNKCJA NAGRODY DO TRENINGU PPO ***

        Ta funkcja oblicza sygnał nagrody, który trenuje agenta PPO.
        Nagroda jest oparta na metrykach optymalizacji przepływu ruchu:

        SKŁADOWE NAGRODY:
        1. Nagroda za średnią prędkość: +2.0 * średnia_prędkość (wspiera ruch pojazdów)
        2. Kara za czas oczekiwania: -0.1 * średni_czas_oczekiwania (zniechęca do długiego czekania)
        3. Kara za długość kolejki: -0.5 * zatrzymane_pojazdy (zapobiega kumulacji ruchu)
        4. Nagroda za przepustowość: +0.2 * max(0, 20-liczba_pojazdów) (nagradza efektywne oczyszczanie)
        5. Kara za bezpieczeństwo: -1.0 za każde gwałtowne hamowanie (uwzględnienie bezpieczeństwa)
        6. Nagroda za właściwą zmianę świateł: +2 (Jeśli r -> y -> g/G lub g/G -> y -> r) Badamy, czy zmiana świateł jest właściwa (musimy się dostać do historii i to z niej wyliczyć tą karę))
        7. Nagroda za minimalne czasy na zmianę świateł: () Myślę, że te wszystkie z światami można wywalić potem w trakcie uczenia
        8. Kara za teleportatcje
        """
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return -10

            reward = 0

            # Collect traffic metrics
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

                    if speed < 0.1:  # Vehicle is essentially stopped
                        stopped_vehicles += 1

            # Calculate reward components
            if total_vehicles > 0:
                # nagroda za przeciętną prędkość (wspomaga ruch)
                avg_speed = total_speed / total_vehicles
                reward += avg_speed * 2.0

                # Kara za czas czekania
                avg_waiting = total_waiting / total_vehicles
                reward -= avg_waiting * 0.1

                # Kara za długość kolejek (Zniechęca do długich kolejek)
                queue_penalty = stopped_vehicles * 0.5
                reward -= queue_penalty

                # Nagroda za przepustowość
                throughput_bonus = max(0, 20 - total_vehicles) * 0.2
                reward += throughput_bonus
                greens = ['g', 'G']

                # Nagroda za właściwą zmianę świateł
                lights_history_list = list(self.lights_history)
                lights_bonus = 0
                for light in range(len(self.lights_history[0])):
                    # Bezpośrednia zmiana z zielonego na czerwony
                    if lights_history_list[0][light] == 'r' and lights_history_list[1][light] in greens:
                        lights_bonus -= 1
                    # Bezpośrednia zmiana z czerwonego na zielony
                    if lights_history_list[0][light] in greens and lights_history_list[1][light] == 'r':
                        lights_bonus -= 1
                    # Zmiana z zielonego na żółty przez 3 sekundy na czerwony
                    if lights_history_list[0][light] == 'r' and lights_history_list[1][light] == 'y' and lights_history_list[2][light] == 'y' and lights_history_list[3][light] == 'y' and lights_history_list[4][light] in greens:
                        lights_bonus += 2.5
                    # Zmiana z zielonego na żółty przez 1 sekundę na czerwony
                    if lights_history_list[0][light] in greens and lights_history_list[1][light] == 'y' and lights_history_list[2][light] == 'r':
                        lights_bonus += 1.5
                    # Trzymywania światała zielonego dłużej dla zachowania naturalności
                    if lights_history_list[0][light] == lights_history_list[1][light] == lights_history_list[2][light] and lights_history_list[0][light] in greens:
                        # dajemy niższą wagę nagrody, żeby jednak częściej włączone były czerwone światała niż zielone
                        lights_bonus += 0.4
                    # Trzymywania światała czerwonego dłużej dla zachowania naturalności
                    if lights_history_list[0][light] == lights_history_list[1][light] == lights_history_list[2][light] == 'r':
                        lights_bonus += 0.5


                reward += lights_bonus



            vehicle_ids = traci.vehicle.getIDList()
            for vehicle_id in vehicle_ids:
                try:
                    # Kara za zbyt mocne hamowanie
                    acc = traci.vehicle.getAcceleration(vehicle_id)
                    max_decel = traci.vehicle.getDecel(vehicle_id)
                    if acc < -0.8 * max_decel:
                        reward -= 1.0
                except:
                    continue

            # kara za teleportowanie
            teleporting_vehicle_ids = traci.simulation.getStartingTeleportIDList()
            for vehicle_id in teleporting_vehicle_ids:
                reward -= 1.0



            # Śledzenie nagrody
            self.reward_history.append(reward)
            return reward

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
            print(f"TraCI error in get_reward: {e}")
            return -10


class PPOBuffer:
    """Bufor na dane, tj. pojemnik na epizod do późniejszego przetworzenia"""

    def __init__(self, size, state_dim, action_dim, device):
        # wielkość buforu (2048)
        self.size = size
        # cuda
        self.device = device

        # Przechowywanie

        # Przechowywane stany
        self.states = torch.zeros((size, state_dim), dtype=torch.float32, device=device)
        # Przechowywane akcje
        self.actions = torch.zeros((size, action_dim), dtype=torch.float32, device=device)
        # logarytmy prawdopodobieństwa wylosowania akcji wdg aktualnej polityki
        self.log_probs = torch.zeros(size, dtype=torch.float32, device=device)
        # nagrody od środowiska
        self.rewards = torch.zeros(size, dtype=torch.float32, device=device)
        # przewidywana wartość stanu. Używana do obliczania advantage function
        self.values = torch.zeros(size, dtype=torch.float32, device=device)
        # flagi końca epizodu - agent wie gdzie przerwać pracę
        self.dones = torch.zeros(size, dtype=torch.bool, device=device)

        # wskaźnik pozycji
        self.ptr = 0
        # flaga czy buffer jest full
        self.full = False

    def store(self, state, action, log_prob, reward, value, done):
        """Store a single transition"""
        self.states[self.ptr] = torch.tensor(state, dtype=torch.float32, device=self.device)
        self.actions[self.ptr] = torch.tensor(action, dtype=torch.float32, device=self.device)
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
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        # PPO hyperparameters
        self.gamma = 0.99
        self.lam = 0.95
        self.clip_ratio = 0.2
        self.target_kl = 0.025
        self.policy_epochs = 5
        self.value_epochs = 5

        # PPO Buffer
        self.buffer = PPOBuffer(size=2048, state_dim=state_size, action_dim=action_size, device=device)

        # Training tracking
        self.training_step = 0
        self.actor_loss_history = deque(maxlen=1000)
        self.critic_loss_history = deque(maxlen=1000)

    def get_action_and_value(self, state, junction):
        """Get action using PPO policy"""
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # PPO Action Selection
            action_logits = self.actor(state_tensor)
            action_probs = F.softmax(action_logits, dim=-1)

            # PPO Critic Value
            value = self.critic(state_tensor).squeeze()

            # Sample action from PPO policy
            dist = torch.distributions.Categorical(action_probs)
            action_indices = dist.sample()
            log_prob = dist.log_prob(action_indices).sum()

            # Convert to signal string
            probs_numpy = action_probs.cpu().numpy().flatten()
            signal_string = junction.decode_signal_action(probs_numpy)

            return signal_string, probs_numpy, log_prob, value

    def update_policy(self):
        """Update PPO policy"""
        # Get all data from buffer
        states, actions, old_log_probs, rewards, old_values, dones = self.buffer.get_all()

        if len(states) == 0:
            return

        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, old_values, dones)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Update policy
        policy_loss_total = 0
        for epoch in range(self.policy_epochs):
            action_logits = self.actor(states)
            action_probs = F.softmax(action_logits, dim=-1)

            dist = torch.distributions.Categorical(action_probs)
            action_indices = torch.argmax(actions, dim=1)
            new_log_probs = dist.log_prob(action_indices)

            ratio = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

            policy_loss_total += actor_loss.item()

            # Check KL divergence for early stopping
            kl = (old_log_probs - new_log_probs).mean()
            if kl > self.target_kl:
                break

        # Update critic
        value_loss_total = 0
        for epoch in range(self.value_epochs):
            current_values = self.critic(states).squeeze()
            critic_loss = F.mse_loss(current_values, returns)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            value_loss_total += critic_loss.item()

        # Track losses
        avg_actor_loss = policy_loss_total / self.policy_epochs
        avg_critic_loss = value_loss_total / self.value_epochs

        self.actor_loss_history.append(avg_actor_loss)
        self.critic_loss_history.append(avg_critic_loss)
        self.training_step += 1

        # Print training info
        if self.training_step % 10 == 0:
            recent_actor_loss = np.mean(list(self.actor_loss_history)[-10:])
            recent_critic_loss = np.mean(list(self.critic_loss_history)[-10:])

            print(f"Training step {self.training_step}")
            print(f"  Actor Loss: {recent_actor_loss:.4f}")
            print(f"  Critic Loss: {recent_critic_loss:.4f}")

        # Clear buffer
        self.buffer.clear()

    def compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation"""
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

            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            gae = delta + self.gamma * self.lam * next_non_terminal * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return advantages, returns


def save_model(actor, critic, episode, path="models"):
    os.makedirs(path, exist_ok=True)
    torch.save({
        'episode': episode,
        'actor': actor.state_dict(),
        'critic': critic.state_dict(),
    }, os.path.join(path, f"ppo_checkpoint{datetime.today().strftime('%Y-%m-%d %H:%M:%S')}.pth"))
    print(f"[SAVING] Episode {episode}")


def load_latest_model(actor, critic, path="models"):
    checkpoints = glob.glob(os.path.join(path, "ppo_checkpoint*.pth"))

    if not checkpoints:
        print("[LOADING] No checkpoint found, starting from scratch")
        return 0

    latest_checkpoint = max(checkpoints, key=os.path.getmtime)
    checkpoint = torch.load(latest_checkpoint, map_location='cpu')
    actor.load_state_dict(checkpoint['actor'])
    critic.load_state_dict(checkpoint['critic'])

    print(f"[LOADING] Loaded episode {checkpoint['episode']}")
    return checkpoint['episode'] + 1


def finding_files(folder_path="C:/Users/mateu/PycharmProjects/RL_sumo/training_scenarios"):
    # Wyszukiwanie wszystkich plików .sumocfg
    cfg_files = glob.glob(os.path.join(folder_path, '*.sumocfg'))
    for cfg_file in cfg_files:
        print(f"Otwieram plik: {cfg_file}")

    return cfg_files


def finding_files2():
    """Find all .sumocfg files from different difficulty folders"""
    folders = {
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



def ppo_main_loop(cfg_files, f_id, episodes, junction=None, agent=None, use_gui=False):
    """Main training loop"""
    training_memory = []
    for episode in range(episodes):
        print(f"\n=== Episode {episode} ===")

        try:
            print(cfg_files[f_id])
            start_sumo(gui=use_gui, sumo_cfg_=cfg_files[f_id])

            # Initialize junction and agent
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

                # Use PPO controller
                agent = PPOController(state_size=state_size, action_size=action_size)

                # Load model on initialization
                start_episode = load_latest_model(
                    actor=agent.actor,
                    critic=agent.critic,
                )

            # Save model periodically
            if episode % 5 == 0 and episode > 0:
                save_model(
                    actor=agent.actor,
                    critic=agent.critic,
                    episode=episode
                )

            total_reward = 0
            episode_memory = []
            episode_mean_reward = []
            episode_count_actions = []
            episode_rewards = []
            episode_actions = []

            # Run simulation steps
            for step in range(3600):
                try:
                    if not traci.isLoaded():
                        break

                    traci.simulationStep()

                    if traci.simulation.getMinExpectedNumber() <= 0:
                        break

                    # Get current state
                    state = junction.get_state()

                    # Get action using PPO
                    signal_string, action_probs, log_prob, value = agent.get_action_and_value(state, junction)

                    # Apply signal
                    success = junction.apply_signal_string(signal_string)
                    if not success:
                        break

                    # Nagroda
                    reward = junction.get_reward()
                    total_reward += reward

                    # Tworzenie pamięci
                    episode_actions.append(signal_string)
                    episode_rewards.append(reward)


                    # Log rewards periodically
                    if step % 200 == 0:
                        mean_reward = np.mean(episode_rewards)
                        episode_mean_reward.append(mean_reward)
                        Gs = sum([list(signal_string).count('G') for signal_string in episode_actions])
                        gs = sum([list(signal_string).count('g') for signal_string in episode_actions])
                        ys = sum([list(signal_string).count('y') for signal_string in episode_actions])
                        rs = sum([list(signal_string).count('r') for signal_string in episode_actions])
                        episode_count_actions.append([Gs, gs, ys, rs])

                        episode_rewards = []
                        episode_actions = []
                        print(f"Step {step}: Reward: {reward:.2f}, Signal: {signal_string}")

                    done = (step >= 3599)

                    # Store in buffer
                    agent.buffer.store(state, action_probs, log_prob, reward, value, done)

                    # Update policy when buffer is full
                    if agent.buffer.full:
                        agent.update_policy()
                except IndexError:
                    pass
                except Exception as e:
                    print(f"Error during simulation step {step}: {e}")
                    break

            # Final policy update
            if not agent.buffer.full and agent.buffer.ptr > 0:
                agent.update_policy()

            # Episode statistics
            avg_reward = np.mean(episode_rewards) if episode_rewards else 0
            print(f"Episode {episode} finished:")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Average reward per step: {avg_reward:.4f}")
            print(f"  Steps completed: {len(episode_rewards)}")

            episode_memory.append(
                [episode_count_actions, episode_mean_reward, total_reward, cfg_files[f_id], avg_reward])
            training_memory.append(episode_memory)


        except Exception as e:
            print(f"Error in episode {episode}: {e}")
        finally:
            try:
                if traci.isLoaded():
                    traci.close()
            except:
                pass

    return junction, agent, training_memory


def save_training_to_csv(training_memory, filename="training_log.csv"):
    header = ["episode", "total_reward", "avg_reward", "cfg_file", "mean_rewards", "action_counts"]
    file_exists = os.path.exists(filename)

    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(header)

        for episode_memory in training_memory:
            for data in episode_memory:
                episode_count_actions, episode_mean_reward, total_reward, cfg_file, avg_reward = data
                writer.writerow([
                    len(training_memory) - 1,
                    total_reward,
                    avg_reward,
                    cfg_file,
                    episode_mean_reward,
                    episode_count_actions
                ])

# Main training loop
def main():
    cfg_files = finding_files()
    print(cfg_files)
    junction = None
    agent = None

    num_of_episodes = []

    # chce zmienić to tak, żeby każdy z epizodów był po kolei 2 razy w treningu
    # Trening na moich scenariuszach
    for f_id in range(5, 10):
        episodes = 2
        num_of_episodes.append(episodes)
        junction, agent, training_memory = ppo_main_loop(cfg_files, f_id, episodes, junction, agent, use_gui=False)
        save_training_to_csv(training_memory)


    for f_id in range(1, 5):
        episodes = 2
        num_of_episodes.append(episodes)
        junction, agent, training_memory = ppo_main_loop(cfg_files, f_id, episodes, junction, agent)
        save_training_to_csv(training_memory)


    cfg_files2 = finding_files2()
    print(cfg_files2)

    # Traning na scenariuszach z OSM WebWizard
    for f_id in range(len(cfg_files2)):
        episodes = 2
        num_of_episodes.append(episodes)
        junction, agent, training_memory = ppo_main_loop(cfg_files2, f_id, episodes, junction, agent, use_gui=False)
        save_training_to_csv(training_memory)

    episodes = 2
    f_id = 0
    num_of_episodes.append(episodes)
    junction, agent, training_memory = ppo_main_loop(cfg_files, f_id, episodes, junction, agent, use_gui=True)
    save_training_to_csv(training_memory)

    print(f"Total episodes trained: {sum(num_of_episodes)}")



if __name__ == "__main__":
    main()

