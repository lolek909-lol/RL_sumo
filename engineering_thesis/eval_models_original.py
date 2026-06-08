from matplotlib import pyplot as plt

try:
    from DQN_training_clean import (
        dqn_main_loop, Junction as DQNJunction,
        DQNController, start_sumo, save_model, finding_files, finding_files2, os, load_model as Load
    )
    from DQN_P_T_C import (
        dqn_main_loop as phase_main_loop,
        Junction as PhaseJunction,
        DQNController as PhaseDQNController,
        load_model as PhaseLoad,
    )
    from comparison import TrafficMetricsEvaluator
    import traci
    DQN_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Uwaga: Nie można zaimportować modułów: {e}")
    DQN_AVAILABLE = False

from dqn_model import *
import numpy as np
import pandas as pd

def starting_training(episode):
    junction = None
    agent = None

    # Ładowanie numeru teraźniejszego epizodu
    start_episode = 0
    if os.path.exists("models_dqn_clean"):
        # Try to load latest model to get episode number
        temp_q_network = StringGeneratorNet2(in_features=14, num_outputs=28)
        temp_target_network = StringGeneratorNet2(in_features=14, num_outputs=28)
        start_episode = Load(temp_q_network, temp_target_network, episode=episode)
        del temp_q_network, temp_target_network
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode

def starting_training_phase(episode):
    junction = None
    agent = None

    # Ładowanie numeru teraźniejszego epizodu
    start_episode = 0
    if os.path.exists("models_dqn_phases_clean"):
        # Try to load latest model to get episode number
        temp_q_network = StringGeneratorNet2(in_features=15, num_outputs=8)
        temp_target_network = StringGeneratorNet2(in_features=15, num_outputs=8)
        start_episode = PhaseLoad(temp_q_network, temp_target_network, episode=episode)
        del temp_q_network, temp_target_network
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode

def eval():
    cfg_files = finding_files()
    print(cfg_files)

    cfg_files2 = finding_files2()
    print(cfg_files2)

    eval_flag = True
    use_gui = False

    x = []
    episodes_mean_reward = []
    episodes_phase_mean_reward = []

    efficiency_score = []
    efficiency_score_phase = []

    safety_score = []
    safety_score_phase = []

    comfort_score = []
    comfort_score_phase = []

    overall_score = []
    overall_score_phase = []

    for i in range(0, 360, 10):
        if i == 0:
            i = 1
        x.append(i)

        f_id = len(cfg_files2) - 4
        junction, agent, start_episode = starting_training(episode=i)
        current_episode = start_episode
        episodes = 1
        junction, agent, training_memory, current_episode, episode_rewards, summary, df = dqn_main_loop(
            cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode,
            evaluation=eval_flag
        )
        episode_reward = np.mean(episode_rewards)
        episodes_mean_reward.append(episode_reward)

        efficiency_score.append(summary['efficiency_score'])
        safety_score.append(summary['safety_score'])
        comfort_score.append(summary['comfort_score'])
        overall_score.append(summary['overall_score'])



        junction, agent, start_episode = starting_training_phase(episode=i)
        current_episode = start_episode
        junction, agent, training_memory, current_episode, episode_rewards, summary, df = phase_main_loop(
            cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode,
            evaluation=eval_flag
        )
        episode_reward_phase = np.mean(episode_rewards)
        episodes_phase_mean_reward.append(episode_reward_phase)

        efficiency_score_phase.append(summary['efficiency_score'])
        safety_score_phase.append(summary['safety_score'])
        comfort_score_phase.append(summary['comfort_score'])
        overall_score_phase.append(summary['overall_score'])

    df = pd.DataFrame({
        "episode": x,
        "dqn_reward": episodes_mean_reward,
        "phase_reward": episodes_phase_mean_reward,
        "efficiency_score": efficiency_score,
        "safety_score": safety_score,
        "comfort_score": comfort_score,
        "overall_score": overall_score,
        "efficiency_score_phase": efficiency_score_phase,
        "safety_score_phase": safety_score_phase,
        "comfort_score_phase": comfort_score_phase,
        "overall_score_phase": overall_score_phase,
    })

    df.to_csv("episodes_rewards.csv", index=False)
    print("[CSV] Plik episodes_rewards.csv zapisany.")
    return df

def plot():

    # df = eval()
    df = pd.read_csv("episodes_rewards.csv")
    print(df.head())
    x = df["episode"]
    dqn_reward = df["dqn_reward"]
    phase_reward = df["phase_reward"]
    efficiency_score = df["efficiency_score"]
    safety_score = df["safety_score"]
    comfort_score = df["comfort_score"]
    overall_score = df["overall_score"]
    efficiency_score_phase = df["efficiency_score_phase"]
    safety_score_phase = df["safety_score_phase"]
    comfort_score_phase = df["comfort_score_phase"]
    overall_score_phase = df["overall_score_phase"]


    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 1)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[1, 0])
    ax00.plot(x, dqn_reward, alpha=0.5, color='red')
    ax00.scatter(x, dqn_reward, color='red')
    ax01.plot(x, phase_reward, alpha=0.5, color='blue')
    ax01.scatter(x, phase_reward, color='blue')
    fig.suptitle(f'Wartość nagrody zależnie od epizodu dla modeli', fontsize=16,
                 fontweight='bold')

    ax00.set_ylabel('Nagroda')
    ax01.set_ylabel('Nagroda')
    ax01.set_xlabel('epizod uczenia')
    ax00.set_xlabel('epizod uczenia')

    plt.show()
    plt.close()

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 1)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[1, 0])
    ax00.plot(x, overall_score, alpha=0.5, color='red')
    ax00.scatter(x, overall_score, color='red')
    ax01.plot(x, overall_score_phase, alpha=0.5, color='blue')
    ax01.scatter(x, overall_score_phase, color='blue')
    fig.suptitle(f'Wynik ogólny zależnie od epizodu', fontsize=16,
                 fontweight='bold')

    plt.show()



if __name__ == "__main__":
    plot()
