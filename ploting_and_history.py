import csv
import os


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
                    len(training_memory) - 1,  # lub episode — możesz też przekazać jawnie
                    total_reward,
                    avg_reward,
                    cfg_file,
                    episode_mean_reward,
                    episode_count_actions
                ])


