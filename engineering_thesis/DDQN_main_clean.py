from DDQN_training_clean import *
import winsound
import time
import pandas as pd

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

    current_episode = 0
    start_episode = current_episode
    summaries = []
    episode_rewardss = []

    cfg_files2 = random.sample(cfg_files2, 18)
    print(cfg_files2)
    count = 0

    # --- INICJALIZACJA AGENTA I SKRZYŻOWANIA ---
    starting_training()
    start_sumo(gui=False, sumo_cfg_=cfg_files2[0])
    junction_ids = traci.trafficlight.getIDList()
    if not junction_ids:
        traci.close()
        return None, None, [], start_episode

    # Tworzymy obiekt Junction (który teraz sam grupuje pasy!)
    junction = Junction(junction_id=junction_ids[0])

    # get_state() zwraca [waiting_groups + signal_groups], więc state_size będzie wyglądał jak poniżej:
    state_size = junction.num_action_groups * 2
    action_size = junction.get_num_actions()  # To zwróci num_groups * 4

    print(f"Agent setup: State Size={state_size}, Action Size={action_size} (Groups={junction.num_action_groups})")

    agent = DDQNController(state_size=state_size, action_size=action_size, evaluation=False)

    if start_episode == 0:
        loaded_episode = load_latest_model(agent.q_network, agent.target_network)
        print()
        print(f"[LOADED] Episode {loaded_episode}, phase")
        print()
        if loaded_episode > 0:
            current_episode = loaded_episode

    traci.close()

    for z in range(4):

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

    pd.DataFrame(summaries).to_csv("training_summary.csv")
    pd.DataFrame(episode_rewardss).to_csv("episode_rewards.csv")

if __name__ == "__main__":
    main()

'''
 for z in range(1):
        # for i in range(20):
        #     for f_id in range(5):
        #         episodes = 1
        #         junction, agent, training_memory, current_episode, episode_rewards = dqn_main_loop(
        #             cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
        #         )
        #         save_training_to_csv(training_memory)
        # save_model(agent.q_network, agent.target_network, current_episode - 1)

        for x in range(5):
            # scenariusze z netedit

            for f_id in range(5, 10):
                junction, agent, start_episode = starting_training()
                current_episode = start_episode
                episodes = 2
                junction, agent, training_memory, current_episode, episode_rewards, summary, df = dqn_main_loop(
                    cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode, evaluation=eval_flag
                )
                save_training_to_csv(training_memory)
                save_model(agent.q_network, agent.target_network, current_episode - 1)
                np.mean(episode_rewards)


        for i in range(5):
            for f_id in range(5, 9):
                junction, agent, start_episode = starting_training()
                current_episode = start_episode
                episodes = 2
                junction, agent, training_memory, current_episode, episode_rewards, summary, df = dqn_main_loop(
                    cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
                )
                save_training_to_csv(training_memory)
                save_model(agent.q_network, agent.target_network, current_episode - 1)

        for i in range(5):
            for f_id in range(9, 14):
                junction, agent, start_episode = starting_training()
                current_episode = start_episode
                episodes = 2
                junction, agent, training_memory, current_episode, episode_rewards = dqn_main_loop(
                    cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode, evaluation=eval_flag
                )
                save_training_to_csv(training_memory)
                save_model(agent.q_network, agent.target_network, current_episode - 1)

            for f_id in range(14, len(cfg_files2)):
                f_id = len(cfg_files2) - 1
                junction, agent, start_episode = starting_training()
                current_episode = start_episode
                episodes = 2
                junction, agent, training_memory, current_episode, episode_rewards = dqn_main_loop(
                    cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode, evaluation=eval_flag
                )
                save_training_to_csv(training_memory)
                save_model(agent.q_network, agent.target_network, current_episode - 1)

        # test
        # use_gui = False


        for x in range(2):
            # moje scenariusze



            for f_id in range(1, 5):
                episodes = 2
                junction, agent, start_episode = starting_training()
                current_episode = start_episode
                junction, agent, training_memory, current_episode, episode_rewards = dqn_main_loop(
                    cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
                )

                save_training_to_csv(training_memory)
                save_model(agent.q_network, agent.target_network, current_episode - 1)


            junction, agent, start_episode = starting_training()
            episodes = 2
            f_id = 0
            junction, agent, training_memory, current_episode, episode_rewards = dqn_main_loop(
                cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
            )
            save_training_to_csv(training_memory)
'''
