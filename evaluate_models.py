from matplotlib import pyplot as plt

try:
    from DDQN_training_clean import (
        ddqn_main_loop, Junction as DDQNJunction,
        DDQNController, start_sumo, save_model, finding_files, finding_files2, os, load_model as Load
    )
    from DDQN_P_T_C import (
        ddqn_main_loop as phase_main_loop,
        Junction as PhaseJunction,
        DDQNController as PhaseDDQNController,
        load_model as PhaseLoad,
    )
    from comparison import TrafficMetricsEvaluator
    import traci
except ImportError as e:
    print(f"⚠️ Uwaga: Nie można zaimportować modułów: {e}")

from ddqn_model import *
import numpy as np
import pandas as pd
import glob

def finding_files2():
    folders = {
        "easy_count_20": "C:/Users/mateu/Sumo/easy_count_20",
        "medium_count_50": "C:/Users/mateu/Sumo/medium_count_50",
        "hard_count_80": "C:/Users/mateu/Sumo/hard_count_80"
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
        temp_q_network = StringGeneratorNet2(in_features=14, num_outputs=6)
        temp_target_network = StringGeneratorNet2(in_features=14, num_outputs=6)
        start_episode = PhaseLoad(temp_q_network, temp_target_network, episode=episode)
        del temp_q_network, temp_target_network
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode


def _fixed_time(cfg_file):
    scores = []
    for _ in range(5):
        try:
            start_sumo(gui=False, sumo_cfg_=cfg_file)
            junction_ids = traci.trafficlight.getIDList()
            if not junction_ids:
                traci.close()
                continue

            evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
            evaluator.reset()

            for step in range(3600):
                traci.simulationStep()
                if traci.simulation.getMinExpectedNumber() <= 0 and step > 100:
                    break
                evaluator.collect_step_metrics()

            summary = evaluator.calculate_episode_summary()
            if summary:
                scores.append(summary['overall_score'])
        # except Exception as e:
        #     print(f"Błąd w Fixed-Time: {e}")
        finally:
            if traci.isLoaded():
                traci.close()

    mean_score = np.mean(scores) if scores else 0
    print(f"  -> Średnia Fixed-Time: {mean_score:.2f}")
    return mean_score

def eval(cfg_files2, f_id, step):

    eval_flag = True
    use_gui = False

    x = []
    x_phase = []
    episodes_mean_reward = []
    episodes_phase_mean_reward = []


    overall_score = []
    overall_score_phase = []
    errors = 0

    for i in range(0, 1020, step):
        try:
            if i == 0:
                i = 4
            x_phase.append(i)

            start_sumo(gui=False, sumo_cfg_=cfg_files2[f_id])
            junction_ids = traci.trafficlight.getIDList()

            junction = PhaseJunction(junction_id=junction_ids[0])
            state_size = len(junction.lanes) + junction.num_phases + 1
            num_phases = junction.num_phases

            print(f"Agent setup: State Size={state_size}, Action Size={num_phases})")

            agent = PhaseDDQNController(state_size=state_size, num_phases=num_phases, evaluation=True)

            traci.close()
            current_episode = PhaseLoad(agent.q_network, agent.target_network, episode=i)

            episodes = 1

            junction, agent, training_memory, current_episode, episode_rewards, summary, df = phase_main_loop(junction_ids,
                cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode,
                evaluation=eval_flag
            )
            episode_reward_phase = np.mean(episode_rewards)
            episodes_phase_mean_reward.append(episode_reward_phase)

            overall_score_phase.append(summary['overall_score'])
        except:
            episodes_phase_mean_reward.append(np.nan)
            x_phase.append(i)
            overall_score_phase.append(np.nan)
            errors += 1
            pass

    for i in range(0, 721, step):
        try:
            if i == 0:
                i = 4
            if i == 720:
                i = 719
            x.append(i)
            start_sumo(gui=False, sumo_cfg_=cfg_files2[f_id])
            junction_ids = traci.trafficlight.getIDList()

            junction = DDQNJunction(junction_id=junction_ids[0])
            state_size = junction.num_action_groups * 2
            action_size = junction.get_num_actions()  # To zwróci num_groups * 4
            print(
                f"Agent setup: State Size={state_size}, Action Size={action_size} (Groups={junction.num_action_groups})")

            agent = DDQNController(state_size=state_size, action_size=action_size, evaluation=True)

            traci.close()
            current_episode = Load(agent.q_network, agent.target_network, episode=i)

            episodes = 1
            junction, agent, training_memory, current_episode, episode_rewards, summary, df = ddqn_main_loop(junction_ids,
                cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode,
                evaluation=eval_flag
            )
            episode_reward = np.mean(episode_rewards)
            episodes_mean_reward.append(episode_reward)

            overall_score.append(summary['overall_score'])
        except Exception as e:
            episodes_mean_reward.append(np.nan)
            x.append(i)
            overall_score.append(np.nan)
            errors += 1
            pass


    df = pd.DataFrame({
        "episode": x,
        "dqn_reward": episodes_mean_reward,
        "overall_score": overall_score,
    })

    df_phases = pd.DataFrame({
        "episode_phase": x_phase,
        "phase_reward": episodes_phase_mean_reward,
        "overall_score_phase": overall_score_phase,
    })


    df.to_csv(f"episodes_rewards{f_id}_{step}.csv", index=False)
    df_phases.to_csv(f"episodes_phase_rewards{f_id}_{step}.csv", index=False)
    print("[CSV] Plik episodes_rewards.csv zapisany.")
    print(f"Ilość błędów {errors}")
    return df,df_phases, f_id

def plot(f_id, cfg_files2, step):


    # df, df_phase, f_id = eval(cfg_files2, f_id, step)
    overall_score_fixie = _fixed_time(cfg_files2[f_id])
    try:
        df = pd.read_csv(f"episodes_rewards{f_id}_{step}.csv")
        df_phase = pd.read_csv(f"episodes_phase_rewards{f_id}_{step}.csv")
    except:
        df = pd.read_csv(f"episodes_rewards{f_id}.csv")
        df_phase = pd.read_csv(f"episodes_phase_rewards{f_id}.csv")
    print(df.head())
    x = df["episode"]
    x_phase = df_phase["episode_phase"]

    dqn_reward = df["dqn_reward"]
    phase_reward = df_phase["phase_reward"]

    overall_score = df["overall_score"]
    overall_score_phase = df_phase["overall_score_phase"]


    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 1)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[1, 0])

    ax00.plot(x, dqn_reward, alpha=0.5, color='red', label='Model niezależny od faz')
    ax00.scatter(x, dqn_reward, color='red')
    ax01.plot(x_phase, phase_reward, alpha=0.5, color='blue', label='Model fazowy')
    ax01.scatter(x_phase, phase_reward, color='blue')


    fig.suptitle(f'Wartość nagrody zależnie od epizodu dla modeli', fontsize=16,
                 fontweight='bold')

    ax00.set_ylabel('Nagroda')
    ax00.set_xlabel('Epizod uczenia', loc='left')
    ax01.set_ylabel('Nagroda')
    ax01.set_xlabel('Epizod uczenia', loc='left')
    ax00.set_title('Model niezależny od faz', loc='right')
    ax01.set_title('Model fazowy', loc='right')



    plt.show()
    plt.close()

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(1, 1)

    ax00 = fig.add_subplot(gs[0, 0])

    ax00.plot(x, overall_score, alpha=0.5, color='red', label='Model niezależny od faz')
    ax00.scatter(x, overall_score, color='red')
    ax00.plot(x_phase, overall_score_phase, alpha=0.5, color='blue', label='Model fazowy')
    ax00.scatter(x_phase, overall_score_phase, color='blue')

    ax00.axhline(y=overall_score_fixie, color='green', linestyle='--', linewidth=2,
                 label=f'Średnia z 5 przebiegów dla algorytmu stało-czasowego ({overall_score_fixie:.1f})')


    ax00.set_ylabel('Wynik ogólny')
    ax00.set_xlabel('Epizod uczenia')
    ax00.legend()



    fig.suptitle(f'Wynik ogólny zależnie od epizodu', fontsize=16,
                 fontweight='bold')

    plt.show()

def plot2(step):
    df1 = pd.read_csv(f"episodes_rewards0_{step}.csv")
    df1_phase = pd.read_csv(f"episodes_phase_rewards0_{step}.csv")

    df2 = pd.read_csv(f"episodes_rewards14_{step}.csv")
    df2_phase = pd.read_csv(f"episodes_phase_rewards14_{step}.csv")

    df3 = pd.read_csv(f"episodes_rewards-1_{step}.csv")
    df3_phase = pd.read_csv(f"episodes_phase_rewards-1_{step}.csv")



    x = df1["episode"]
    x_phase = df1_phase["episode_phase"]

    dqn_reward_1 = df1["dqn_reward"]
    phase_reward_1 = df1_phase["phase_reward"]

    dqn_reward_2 = df2["dqn_reward"]
    phase_reward_2 = df2_phase["phase_reward"]

    dqn_reward_3 = df3["dqn_reward"]
    phase_reward_3 = df3_phase["phase_reward"]




    dqn_reward = [0 for i in range(len(dqn_reward_1))]
    for i in range(len(dqn_reward)):
        dqn_reward[i] = (dqn_reward_1[i] + dqn_reward_2[i] + dqn_reward_3[i]) / 3

    phase_reward = [0 for i in range(len(phase_reward_1))]
    for i in range(len(phase_reward)):
        phase_reward[i] = (phase_reward_1[i] + phase_reward_2[i] + phase_reward_3[i]) / 3




    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 1)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[1, 0])

    ax00.plot(x, dqn_reward, alpha=0.5, color='red', label='Model niezależny od faz')
    ax00.scatter(x, dqn_reward, color='red')
    ax01.plot(x_phase, phase_reward, alpha=0.5, color='blue', label='Model fazowy')
    ax01.scatter(x_phase, phase_reward, color='blue')

    fig.suptitle(f'Wartość nagrody zależnie od epizodu dla modeli', fontsize=16,
                 fontweight='bold')

    ax00.set_ylabel('Nagroda')
    ax00.set_xlabel('Epizod uczenia', loc='left')
    ax01.set_ylabel('Nagroda')
    ax01.set_xlabel('Epizod uczenia', loc='left')
    ax00.set_title('Model niezależny od faz', loc='right')
    ax01.set_title('Model fazowy', loc='right')

    plt.show()


if __name__ == "__main__":
    step = 50
    # cfg_files2 = finding_files2()
    # f_id = -1
    # plot(f_id, cfg_files2, step)
    plot2(step)



