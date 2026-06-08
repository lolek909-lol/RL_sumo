from DDQN_P_T_C import *
import winsound
import time
def generate_sound():
    frequency = 1000
    duration = 1000
    winsound.Beep(frequency, duration)




# Główna pętla treningowa
def main():
    cfg_files = finding_files()
    print(cfg_files)

    cfg_files2 = finding_files2()
    print(cfg_files2)
    print(len(cfg_files2))

    use_gui = False
    eval_flag = False

    # if use_gui:
    #     generate_sound()
    # current_episode = start_episode

    junction, agent, start_episode = starting_training()
    current_episode = start_episode
    episodes = 1

    current_episode = 0
    start_episode = current_episode
    summaries = []
    episode_rewardss = []

    cfg_files2 = cfg_files2[-7:]

    cfg_files2 = random.sample(cfg_files2, 7)
    print(cfg_files2)
    count = 0

    starting_training()
    start_sumo(gui=False, sumo_cfg_=cfg_files2[0])
    junction_ids = traci.trafficlight.getIDList()
    if not junction_ids:
        traci.close()
        return None, None, [], start_episode

    junction = Junction(junction_id=junction_ids[0])
    state_size = len(junction.lanes) + junction.num_phases + 1
    num_phases = junction.num_phases

    print(f"Agent setup: State Size={state_size}, Action Size={num_phases})")

    agent = DDQNController(state_size=state_size, num_phases=num_phases, evaluation=False)

    if start_episode == 0:
        loaded_episode = load_latest_model(agent.q_network, agent.target_network)
        print()
        print(f"[LOADED] Episode {loaded_episode}, phase")
        print()
        if loaded_episode > 0:
            current_episode = loaded_episode

    traci.close()



    for z in range(10):

        for f_id in range(len(cfg_files2)):
            if count > 90:
                eval_flag = True
            episodes = 5
            junction, agent, training_memory, current_episode, episode_rewards, summary, df = ddqn_main_loop(junction_ids,
                cfg_files2, f_id, episodes, agent=agent, junction=junction, use_gui=use_gui, start_episode=current_episode, evaluation=eval_flag
            )
            save_training_to_csv(training_memory)
            save_model(agent.q_network, agent.target_network, current_episode - 1)
            count += 1
            summaries.append(summary)
            episode_rewardss.append(np.mean(episode_rewards))


        generate_sound()

        print(f"\n{'=' * 50}")
        print(f"TRAINING COMPLETED")
        print(f"Episodes trained this session: {current_episode - start_episode}")
        print(f"Total episodes trained: {current_episode}")
        print(f"{'=' * 50}")

    pd.DataFrame(summaries).to_csv("training_summary_phases.csv")
    pd.DataFrame(episode_rewardss).to_csv("episode_rewards_phases.csv")

if __name__ == "__main__":
    main()