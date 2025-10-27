import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime
import pickle
import traci
from dqn_model import start_sumo


class LearningProgressTracker:
    """
    Class to track and visualize learning progress
    """

    def __init__(self, save_dir="learning_progress"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Initialize tracking variables
        self.episode_rewards = []
        self.episode_avg_rewards = []
        self.episode_losses = []
        self.episode_epsilons = []
        self.episode_buffer_sizes = []
        self.episode_signal_changes = []
        self.episode_avg_waiting_times = []
        self.episode_vehicle_counts = []

        # Current episode tracking
        self.current_episode_rewards = []
        self.current_episode_losses = []
        self.current_episode_waiting_times = []
        self.current_episode_vehicle_counts = []
        self.current_signal_changes = 0

    def start_episode(self):
        """Start tracking a new episode"""
        self.current_episode_rewards = []
        self.current_episode_losses = []
        self.current_episode_waiting_times = []
        self.current_episode_vehicle_counts = []
        self.current_signal_changes = 0

    def log_step(self, reward, loss=None, waiting_time=None, vehicle_count=None, signal_changed=False):
        """Log data for a single step"""
        self.current_episode_rewards.append(reward)

        if loss is not None:
            self.current_episode_losses.append(loss)

        if waiting_time is not None:
            self.current_episode_waiting_times.append(waiting_time)

        if vehicle_count is not None:
            self.current_episode_vehicle_counts.append(vehicle_count)

        if signal_changed:
            self.current_signal_changes += 1

    def end_episode(self, epsilon, buffer_size):
        """End current episode and save statistics"""
        # Episode rewards
        total_reward = sum(self.current_episode_rewards)
        avg_reward = np.mean(self.current_episode_rewards) if self.current_episode_rewards else 0

        self.episode_rewards.append(total_reward)
        self.episode_avg_rewards.append(avg_reward)

        # Episode losses
        avg_loss = np.mean(self.current_episode_losses) if self.current_episode_losses else 0
        self.episode_losses.append(avg_loss)

        # Other metrics
        self.episode_epsilons.append(epsilon)
        self.episode_buffer_sizes.append(buffer_size)
        self.episode_signal_changes.append(self.current_signal_changes)

        avg_waiting = np.mean(self.current_episode_waiting_times) if self.current_episode_waiting_times else 0
        self.episode_avg_waiting_times.append(avg_waiting)

        avg_vehicles = np.mean(self.current_episode_vehicle_counts) if self.current_episode_vehicle_counts else 0
        self.episode_vehicle_counts.append(avg_vehicles)

    def save_progress(self, filename=None):
        """Save learning progress to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"learning_progress_{timestamp}.pkl"

        filepath = os.path.join(self.save_dir, filename)

        data = {
            'episode_rewards': self.episode_rewards,
            'episode_avg_rewards': self.episode_avg_rewards,
            'episode_losses': self.episode_losses,
            'episode_epsilons': self.episode_epsilons,
            'episode_buffer_sizes': self.episode_buffer_sizes,
            'episode_signal_changes': self.episode_signal_changes,
            'episode_avg_waiting_times': self.episode_avg_waiting_times,
            'episode_vehicle_counts': self.episode_vehicle_counts,
            'timestamp': datetime.now().isoformat()
        }

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        print(f"Learning progress saved to: {filepath}")
        return filepath

    def load_progress(self, filepath):
        """Load learning progress from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.episode_rewards = data['episode_rewards']
        self.episode_avg_rewards = data['episode_avg_rewards']
        self.episode_losses = data['episode_losses']
        self.episode_epsilons = data['episode_epsilons']
        self.episode_buffer_sizes = data['episode_buffer_sizes']
        self.episode_signal_changes = data['episode_signal_changes']
        self.episode_avg_waiting_times = data['episode_avg_waiting_times']
        self.episode_vehicle_counts = data['episode_vehicle_counts']

        print(f"Learning progress loaded from: {filepath}")

    def plot_learning_progress(self, save_plot=True, show_plot=True):
        """Create comprehensive learning progress plots"""
        if not self.episode_rewards:
            print("No data to plot!")
            return

        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Learning Progress Dashboard', fontsize=16)

        episodes = range(1, len(self.episode_rewards) + 1)

        # 1. Episode Rewards
        axes[0, 0].plot(episodes, self.episode_rewards, 'b-', alpha=0.7, label='Total Reward')
        # Add moving average
        if len(self.episode_rewards) > 10:
            window = min(50, len(self.episode_rewards) // 10)
            moving_avg = np.convolve(self.episode_rewards, np.ones(window) / window, mode='valid')
            axes[0, 0].plot(episodes[window - 1:], moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
        axes[0, 0].set_title('Episode Total Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Average Reward per Step
        axes[0, 1].plot(episodes, self.episode_avg_rewards, 'g-', alpha=0.7)
        if len(self.episode_avg_rewards) > 10:
            window = min(50, len(self.episode_avg_rewards) // 10)
            moving_avg = np.convolve(self.episode_avg_rewards, np.ones(window) / window, mode='valid')
            axes[0, 1].plot(episodes[window - 1:], moving_avg, 'darkgreen', linewidth=2)
        axes[0, 1].set_title('Average Reward per Step')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Avg Reward')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Training Loss
        axes[0, 2].plot(episodes, self.episode_losses, 'orange', alpha=0.7)
        if len(self.episode_losses) > 10:
            window = min(50, len(self.episode_losses) // 10)
            moving_avg = np.convolve(self.episode_losses, np.ones(window) / window, mode='valid')
            axes[0, 2].plot(episodes[window - 1:], moving_avg, 'darkorange', linewidth=2)
        axes[0, 2].set_title('Training Loss')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].grid(True, alpha=0.3)

        # 4. Epsilon (Exploration)
        axes[1, 0].plot(episodes, self.episode_epsilons, 'purple', alpha=0.7)
        axes[1, 0].set_title('Exploration Rate (Epsilon)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True, alpha=0.3)

        # 5. Average Waiting Time
        axes[1, 1].plot(episodes, self.episode_avg_waiting_times, 'red', alpha=0.7)
        if len(self.episode_avg_waiting_times) > 10:
            window = min(50, len(self.episode_avg_waiting_times) // 10)
            moving_avg = np.convolve(self.episode_avg_waiting_times, np.ones(window) / window, mode='valid')
            axes[1, 1].plot(episodes[window - 1:], moving_avg, 'darkred', linewidth=2)
        axes[1, 1].set_title('Average Waiting Time')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Waiting Time (s)')
        axes[1, 1].grid(True, alpha=0.3)

        # 6. Signal Changes per Episode
        axes[1, 2].plot(episodes, self.episode_signal_changes, 'brown', alpha=0.7)
        axes[1, 2].set_title('Signal Changes per Episode')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Number of Changes')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_filename = f"learning_progress_plot_{timestamp}.png"
            plot_path = os.path.join(self.save_dir, plot_filename)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {plot_path}")

        if show_plot:
            plt.show()

        return fig

    def get_summary_stats(self):
        """Get summary statistics of the learning progress"""
        if not self.episode_rewards:
            return None

        stats = {
            'total_episodes': len(self.episode_rewards),
            'best_episode_reward': max(self.episode_rewards),
            'worst_episode_reward': min(self.episode_rewards),
            'final_epsilon': self.episode_epsilons[-1] if self.episode_epsilons else 0,
            'average_loss': np.mean(self.episode_losses) if self.episode_losses else 0,
            'improvement_trend': self.episode_avg_rewards[-10:] if len(
                self.episode_avg_rewards) >= 10 else self.episode_avg_rewards
        }

        # Calculate improvement over last 10% of episodes
        if len(self.episode_avg_rewards) >= 20:
            early_avg = np.mean(self.episode_avg_rewards[:len(self.episode_avg_rewards) // 10])
            late_avg = np.mean(self.episode_avg_rewards[-len(self.episode_avg_rewards) // 10:])
            stats['improvement_percentage'] = ((late_avg - early_avg) / abs(early_avg)) * 100 if early_avg != 0 else 0

        return stats

tracker = LearningProgressTracker()

# Example usage function
def example_usage():
    """
    Example of how to use these functions in your main training loop
    """
    # Initialize tracker
    tracker = LearningProgressTracker()

    # In your training loop:
    for episode in range(100):
        tracker.start_episode()

        # Your simulation loop
        for step in range(1000):
            # ... your simulation code ...

            # Log step data
            # tracker.log_step(reward=reward, loss=loss, waiting_time=avg_waiting,
            #                 vehicle_count=total_vehicles, signal_changed=signal_changed)
            pass

        # End episode
        # tracker.end_episode(epsilon=agent.epsilon, buffer_size=len(agent.replay_buffer))

        # Save progress every 25 episodes
        if episode % 25 == 0:
            tracker.save_progress()
            tracker.plot_learning_progress()

    # Final summary
    summary = tracker.get_summary_stats()
    print("Training Summary:", summary)

    # Run demo after training
    # demo_stats = run_demo_simulation(agent, junction, gui=True)
    # print("Demo Results:", demo_stats)


