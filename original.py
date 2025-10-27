from cmath import phase
from collections import deque
from numpy import dtype
from dqn_model import CriticNet, StringGeneratorNet, start_sumo
import numpy as np
import matplotlib.pyplot as plt
import traci
import torch
from torch import nn
import torch.optim as optim
import os
import torch.nn.functional as F
import random
from sumolib import checkBinary
from ploting_and_history import tracker



class Junction:
    def __init__(self, junction_id):
        self.junction_id = junction_id
        self.lanes = traci.trafficlight.getControlledLanes(self.junction_id)

        # Get traffic light links to understand the structure
        self.links = traci.trafficlight.getControlledLinks(self.junction_id)
        self.num_signals = len([link for link_group in self.links for link in link_group])

        # Define valid signal states
        self.valid_states = ['G', 'g', 'r', 'y']  # Green, green_minor, red, yellow, Red_no_turn

        print(f"Skrzyżowanie {self.junction_id}, kontroluje pasy: {self.lanes}")
        print(f"Skrzyżowanie {self.junction_id}, ma {self.num_signals} sygnałów świetlnych")

        self.state_history = deque(maxlen=20)
        self.current_signal_string = 'r' * self.num_signals  # Start with all red

        # Add reward tracking for better monitoring
        self.previous_reward = 0
        self.reward_history = deque(maxlen=100)

    def get_state(self):
        """Get current state including vehicle counts and current signal string"""
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return [0] * (len(self.lanes) + self.num_signals)

            vehicle_counts = [traci.lane.getLastStepVehicleNumber(lane) for lane in self.lanes]

            # Add current signal string as part of state (encoded as numbers)
            signal_encoded = [self.encode_signal_char(c) for c in self.current_signal_string]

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
            return [0] * (len(self.lanes) * 2 + self.num_signals)  # Updated size

    def encode_signal_char(self, char):
        """Encode signal character to number for neural network"""
        encoding = {'G': 1.0, 'g': 0.8, 'y': 0.0, 'r': -1.0}
        return encoding.get(char, 0.0)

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

    def validate_signal_string(self, signal_string): # może do wyjebania
        """Validate and potentially modify signal string for safety"""
        # Basic safety: ensure we don't have conflicting greens
        # This is a simplified validation - you might need more complex logic
        validated = list(signal_string)

        # Example: if too many signals are green simultaneously, make some yellow
        green_count = sum(1 for c in validated if c in ['G', 'g'])
        if green_count > self.num_signals // 2:
            for i, c in enumerate(validated):
                if c in ['G', 'g'] and green_count > self.num_signals // 3:
                    validated[i] = 'y'
                    green_count -= 1

        return ''.join(validated)

    def apply_signal_string(self, signal_string):
        """Apply the generated signal string to SUMO"""
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return False

            # validated_string = self.validate_signal_string(signal_string) # na chwile robimy sprawdzamy czy będzie sam w stanie nauczyć się unikać konfliktów
            validated_string = signal_string

            traci.trafficlight.setRedYellowGreenState(self.junction_id, validated_string)
            self.current_signal_string = validated_string
            return True

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
            print(f"TraCI error applying signal string {signal_string}: {e}")
            return False
        except Exception as e:
            print(f"Error applying signal string {signal_string}: {e}")
            # Fallback to all red if there's an error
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
        """Calculate reward based on traffic flow and signal efficiency"""
        try:
            # Check if connection is still active
            if not traci.isLoaded():
                return 0

            penalties = []
            vehicle_ids = traci.vehicle.getIDList()

            # Emergency braking penalty
            for vehicle_id in vehicle_ids:
                # if traci.vehicle.getRoadID(vehicle_id).startswith(':'):
                #     penalties.append(-3)  # Reduced penalty for vehicles on junction
                acc = traci.vehicle.getAcceleration(vehicle_id)
                max_decel = traci.vehicle.getDecel(vehicle_id)
                if acc < -1.5 * max_decel:
                    penalties.append(-50)  # Reduced emergency braking penalty

            # Lane-based penalties
            for lane in self.lanes:
                vehicle_count = traci.lane.getLastStepVehicleNumber(lane)
                penalties.append(-vehicle_count * 2)  # Reduced penalty for waiting vehicles

                vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane)

                # Penalty for waiting time (quadratic to encourage flow)
                waiting_time_total = sum(
                    min(traci.vehicle.getWaitingTime(veh_id) ** 1.5, 100) for veh_id in vehicles_on_lane)
                penalties.append(-waiting_time_total * 0.4)

                # Reward for high speeds (encourage flow)
                speeds_reward = sum(traci.vehicle.getSpeed(veh_id) * 0.25 for veh_id in vehicles_on_lane)
                penalties.append(speeds_reward)

            # Signal efficiency penalty
            signal_efficiency_penalty = self.calculate_signal_efficiency_penalty()
            penalties.append(signal_efficiency_penalty)

            total_penalty = sum(penalties)
            reward = total_penalty  # Now it's actually a reward (positive for good performance)

            # Track reward for monitoring
            self.reward_history.append(reward)
            self.previous_reward = reward

            return reward

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
            print(f"TraCI error in get_reward: {e}")
            return -100  # Penalty for connection loss

    def calculate_signal_efficiency_penalty(self):
        """Penalty for inefficient signal patterns"""
        try:
            penalty = 0

            # Penalty for too many red lights when there are vehicles waiting
            red_count = self.current_signal_string.count('r')

            if traci.isLoaded():
                total_vehicles = sum(traci.lane.getLastStepVehicleNumber(lane) for lane in self.lanes)
            else:
                total_vehicles = 0

            if total_vehicles > 0 and red_count > self.num_signals * 0.8:
                penalty -= 20  # Penalty for blocking traffic unnecessarily

            # Small penalty for frequent signal changes (encourage stability)
            if hasattr(self, 'previous_signal_string'):
                changes = sum(1 for a, b in zip(self.current_signal_string, self.previous_signal_string) if a != b)
                penalty -= changes * 1

            self.previous_signal_string = self.current_signal_string
            return penalty

        except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException):
            return 0  # Return 0 penalty if connection is lost

lista_z_strata = []
class TrafficController:
    def __init__(self, state_size, action_size, device="cuda"):
        self.junctions = []

        # Use string generator network instead of simple DQN
        self.policy_net = StringGeneratorNet(in_features=state_size, num_outputs=action_size).to(device)
        self.target_net = StringGeneratorNet(in_features=state_size, num_outputs=action_size).to(device)
        self.critic = CriticNet(in_features=state_size).to(device)

        # Improved learning rates
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        self.device = device
        self.replay_buffer = deque(maxlen=50000)  # Larger buffer
        self.batch_size = 128  # Larger batch size
        self.gamma = 0.95  # Slightly lower discount factor
        self.epsilon = 0.8  # Higher initial exploration
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995

        # Add training tracking
        self.training_step = 0
        self.loss_history = deque(maxlen=1000)

    def act(self, state, junction):
        """Generate action probabilities and convert to signal string"""
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        if np.random.rand() < self.epsilon:
            # Random exploration - generate random valid signal string
            random_probs = np.random.rand(junction.get_num_actions())
            return junction.decode_signal_action(random_probs), random_probs

        with torch.no_grad():
            action_logits = self.policy_net(state_tensor)
            action_probs = F.softmax(action_logits, dim=-1)

            # Convert probabilities to signal string
            probs_numpy = action_probs.cpu().numpy().flatten()
            signal_string = junction.decode_signal_action(probs_numpy)

            return signal_string, probs_numpy

    def remember(self, state, action_probs, reward, next_state, done=False):
        """Store experience in replay buffer"""
        self.replay_buffer.append((state, action_probs, reward, next_state, done))

    def train(self):
        """Train the networks using stored experiences with proper Q-learning"""
        if len(self.replay_buffer) < self.batch_size:
            return

        batch = random.sample(self.replay_buffer, self.batch_size)
        states, action_probs, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        action_probs = torch.tensor(np.array(action_probs), dtype=torch.float32).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.bool).to(self.device)

        # Current Q-values from policy network
        current_q_values = self.policy_net(states)

        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            max_next_q_values = next_q_values.max(1)[0].detach()

            # Calculate target Q-values using Bellman equation
            target_q_values = rewards + (self.gamma * max_next_q_values * ~dones)

        # Get the action indices (convert probabilities back to indices)
        action_indices = torch.argmax(action_probs, dim=1)

        # Get current Q-values for the taken actions
        current_q_values_for_actions = current_q_values.gather(1, action_indices.unsqueeze(1)).squeeze()

        # Calculate loss
        policy_loss = F.mse_loss(current_q_values_for_actions, target_q_values)

        # Update policy network
        self.optimizer.zero_grad()
        policy_loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        """
        # Critic update (state value estimation)
        state_values = self.critic(states).squeeze()
        critic_loss = F.mse_loss(state_values, target_q_values.detach())

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        """ # nie wykorzystujemy krytyka, to jest na razie zwykły DQN

        # Track losses
        self.loss_history.append(policy_loss.item())
        self.training_step += 1

        # Update target network more frequently
        if self.training_step % 50 == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Epsilon decay
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # Print training info periodically
        if self.training_step % 100 == 0:
            avg_loss = np.mean(list(self.loss_history)[-100:]) if self.loss_history else 0
            print(f"Training step {self.training_step}, Avg Loss: {avg_loss:.4f}, Epsilon: {self.epsilon:.4f}")
            lista_z_strata.append((avg_loss, self.training_step))
        if self.training_step % 1200 == 0:
            self.epsilon = 0.8


def save_model(policy_net, target_net, critic, episode, path="models"):
    os.makedirs(path, exist_ok=True)
    torch.save({
        'episode': episode,
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'critic': critic.state_dict(),
    }, os.path.join(path, "checkpoint.pth"))
    print(f"[SAVING] Episode {episode}")


def load_model(policy_net, target_net, critic, path="models/checkpoint.pth"):
    if not os.path.exists(path):
        print("[LOADING] No checkpoint found, starting from scratch")
        return 0

    checkpoint = torch.load(path, map_location='cpu')
    policy_net.load_state_dict(checkpoint['policy_net'])
    target_net.load_state_dict(checkpoint['target_net'])
    critic.load_state_dict(checkpoint['critic'])

    print(f"[LOADING] Loaded episode {checkpoint['episode']}")
    return checkpoint['episode'] + 1


# Main training loop
def main():
    # Initialize agent outside the episode loop
    junction = None
    agent = None

    for episode in range(100):
        print(f"\n=== Episode {episode} ===")

        # You can change this to True to enable GUI
        use_gui = False  # Set to True for GUI mode
        tracker.start_episode()

        try:
            start_sumo(gui=use_gui)

            # Initialize junction and agent only once
            if junction is None:
                junction_ids = traci.trafficlight.getIDList()
                if not junction_ids:
                    print("No traffic lights found!")
                    traci.close()
                    continue

                junction = Junction(junction_id=junction_ids[0])  # Use first junction

                # Calculate state size (vehicle counts + waiting times + current signal encoding)
                state_size = len(junction.lanes) * 2 + junction.num_signals  # Updated size
                action_size = junction.get_num_actions()

                agent = TrafficController(state_size=state_size, action_size=action_size)
                # Load model on initialization
                start_episode = load_model(
                    policy_net=agent.policy_net,
                    target_net=agent.target_net,
                    critic=agent.critic,
                )

            # Save model every 10 episodes
            if episode % 10 == 0 and episode > 0:
                save_model(
                    policy_net=agent.policy_net,
                    target_net=agent.target_net,
                    critic=agent.critic,
                    episode=episode
                )

            total_reward = 0
            episode_rewards = []

            # Run simulation steps
            for step in range(3000):
                try:
                    # Check if simulation is still running
                    if not traci.isLoaded():
                        print("SUMO connection lost, ending episode early")
                        break

                    traci.simulationStep()

                    # Check if simulation has ended
                    if traci.simulation.getMinExpectedNumber() <= 0:
                        print("No more vehicles in simulation, ending episode")
                        break

                    # Get current state
                    state = junction.get_state()

                    # Get action (signal string) from agent
                    signal_string, action_probs = agent.act(state, junction)

                    # Apply signal string to junction
                    success = junction.apply_signal_string(signal_string)
                    if not success:
                        print("Failed to apply signal, ending episode")
                        break

                    # Get reward
                    reward = junction.get_reward()
                    total_reward += reward
                    episode_rewards.append(reward)

                    # Get next state
                    next_state = junction.get_state()

                    # Check if episode should end
                    done = (step >= 2999)

                    # Store experience
                    agent.remember(state, action_probs, reward, next_state, done)

                    # Train agent more frequently
                    if len(agent.replay_buffer) >= agent.batch_size and step % 5 == 0:
                        agent.train()

                except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
                    print(f"TraCI error during simulation step {step}: {e}")
                    break
                except KeyboardInterrupt:
                    print("Training interrupted by user")
                    break

            # Episode statistics
            avg_reward = np.mean(episode_rewards) if episode_rewards else 0
            print(f"Episode {episode} finished:")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Average reward per step: {avg_reward:.4f}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Buffer size: {len(agent.replay_buffer)}")

            if episode % 10 == 0:
                tracker.save_progress()
                tracker.plot_learning_progress()
                if episode == 10:
                    with open("progress.txt", "r") as f:
                        lines = f.readlines()
                        if lines:
                            ostatnia_linia = lines[-1].strip()
                            print(ostatnia_linia)

                with open("progress.txt", "a") as f:
                    for line in lista_z_strata:
                        f.write(f"{line}, {episode}\n")

        except Exception as e:
            print(f"Error in episode {episode}: {e}")
        finally:
            # Always try to close SUMO connection
            try:
                if traci.isLoaded():
                    traci.close()
            except:
                pass

        tracker.end_episode(epsilon=agent.epsilon, buffer_size=len(agent.replay_buffer))


    print("Training completed!")
    summary = tracker.get_summary_stats()
    print("Training Summary:", summary)





if __name__ == "__main__":
    main()