from cmath import phase
from collections import deque
from numpy import dtype
from dqn_model import CriticNet, StringGeneratorNet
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
# from original import *

print(torch.version.cuda)
print(torch.cuda.is_available())

#
# def run_demo_simulation(agent, junction, num_steps=3000, gui=True, verbose=True):
#     """
#     Run a simulation without learning - just to demonstrate the trained agent
#
#     Args:
#         agent: Trained TrafficController instance
#         junction: Junction instance
#         num_steps: Number of simulation steps to run
#         gui: Whether to show SUMO GUI
#         verbose: Whether to print detailed information
#
#     Returns:
#         dict: Statistics from the simulation
#     """
#     print("=== DEMO SIMULATION (NO LEARNING) ===")
#
#     # Disable exploration for demo
#     original_epsilon = agent.epsilon
#     agent.epsilon = 0.0  # No random actions during demo
#
#     try:
#         # Start SUMO
#         # Initialize tracking variables
#         total_reward = 0
#         step_rewards = []
#         signal_changes = []
#         vehicle_counts = []
#         waiting_times = []
#
#         previous_signal = None
#
#         for step in range(num_steps):
#             try:
#                 # Check if simulation is still running
#                 if not traci.isLoaded():
#                     if verbose:
#                         print("SUMO connection lost, ending demo early")
#                     break
#
#                 traci.simulationStep()
#
#                 # Check if simulation has ended
#                 if traci.simulation.getMinExpectedNumber() <= 0:
#                     if verbose:
#                         print("No more vehicles in simulation, ending demo")
#                     break
#
#                 # Get current state
#                 state = junction.get_state()
#
#                 # Get action from trained agent (no exploration)
#                 signal_string, _ = agent.act(state, junction)
#
#                 # Track signal changes
#                 if previous_signal is not None and signal_string != previous_signal:
#                     signal_changes.append(step)
#                 previous_signal = signal_string
#
#                 # Apply signal string to junction
#                 success = junction.apply_signal_string(signal_string)
#                 if not success:
#                     if verbose:
#                         print("Failed to apply signal, ending demo")
#                     break
#
#                 # Get reward and track statistics
#                 reward = junction.get_reward()
#                 total_reward += reward
#                 step_rewards.append(reward)
#
#                 # Track traffic statistics
#                 total_vehicles = sum(traci.lane.getLastStepVehicleNumber(lane) for lane in junction.lanes)
#                 vehicle_counts.append(total_vehicles)
#
#                 # Track average waiting time
#                 total_waiting = 0
#                 vehicle_count = 0
#                 for lane in junction.lanes:
#                     vehicles_on_lane = traci.lane.getLastStepVehicleIDs(lane)
#                     for veh_id in vehicles_on_lane:
#                         total_waiting += traci.vehicle.getWaitingTime(veh_id)
#                         vehicle_count += 1
#
#                 avg_waiting = total_waiting / max(vehicle_count, 1)
#                 waiting_times.append(avg_waiting)
#
#                 # Print progress every 500 steps
#                 if verbose and step % 500 == 0:
#                     print(f"Step {step}: Reward={reward:.2f}, Vehicles={total_vehicles}, "
#                           f"AvgWaiting={avg_waiting:.1f}s, Signal={signal_string}")
#
#             except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException) as e:
#                 if verbose:
#                     print(f"TraCI error during demo step {step}: {e}")
#                 break
#             except KeyboardInterrupt:
#                 print("Demo interrupted by user")
#                 break
#
#         # Calculate final statistics
#         stats = {
#             'total_steps': len(step_rewards),
#             'total_reward': total_reward,
#             'average_reward': np.mean(step_rewards) if step_rewards else 0,
#             'reward_std': np.std(step_rewards) if step_rewards else 0,
#             'max_reward': max(step_rewards) if step_rewards else 0,
#             'min_reward': min(step_rewards) if step_rewards else 0,
#             'signal_changes': len(signal_changes),
#             'avg_vehicles': np.mean(vehicle_counts) if vehicle_counts else 0,
#             'max_vehicles': max(vehicle_counts) if vehicle_counts else 0,
#             'avg_waiting_time': np.mean(waiting_times) if waiting_times else 0,
#             'max_waiting_time': max(waiting_times) if waiting_times else 0,
#             'step_rewards': step_rewards,
#             'vehicle_counts': vehicle_counts,
#             'waiting_times': waiting_times,
#             'signal_changes': signal_changes
#         }
#
#         if verbose:
#             print(f"\n=== DEMO RESULTS ===")
#             print(f"Total steps: {stats['total_steps']}")
#             print(f"Total reward: {stats['total_reward']:.2f}")
#             print(f"Average reward per step: {stats['average_reward']:.4f}")
#             print(f"Signal changes: {stats['signal_changes']}")
#             print(f"Average vehicles: {stats['avg_vehicles']:.1f}")
#             print(f"Average waiting time: {stats['avg_waiting_time']:.1f}s")
#
#         return stats
#
#     except Exception as e:
#         print(f"Error during demo: {e}")
#         return None
#
#     finally:
#         # Restore original epsilon
#         agent.epsilon = original_epsilon
#
#         # Close SUMO
#         try:
#             if traci.isLoaded():
#                 traci.close()
#         except:
#             pass
#
# start_sumo(gui=True)
#
# junction_ids = traci.trafficlight.getIDList()
# junction = Junction(junction_id=junction_ids[0])  # Use first junction
#
# # Calculate state size (vehicle counts + waiting times + current signal encoding)
# state_size = len(junction.lanes) * 2 + junction.num_signals  # Updated size
# action_size = junction.get_num_actions()
#
# agent = TrafficController(state_size=state_size, action_size=action_size)
#
# # Load model on initialization
# start_episode = load_model(
#     policy_net=agent.policy_net,
#     target_net=agent.target_net,
#     critic=agent.critic
# )
#
#
# run_demo_simulation(agent, junction)





