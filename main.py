from PPO_training import *

def starting_training():
    junction = None
    agent = None

    # Ładowanie numeru teraźniejszego epizodu
    start_episode = 0
    if os.path.exists("models"):
        # Try to load latest model to get episode number
        temp_actor = StringGeneratorNet(in_features=45, num_outputs=60)
        temp_critic = CriticNet(in_features=45)
        start_episode = load_latest_model(temp_actor, temp_critic)
        del temp_actor, temp_critic
        print(f"\n{'=' * 50}")
        print(f"STARTING TRAINING FROM EPISODE {start_episode}")
        print(f"{'=' * 50}\n")
    return junction, agent, start_episode

# Główna pętla treningowa
def main():
    cfg_files = finding_files()
    print(cfg_files)


    cfg_files2 = finding_files2()
    print(cfg_files2)

    use_gui = False
    junction, agent, start_episode = starting_training()

    current_episode = start_episode

    for i in range(50):
        for f_id in range(4):
            episodes = 1
            junction, agent, training_memory, current_episode = ppo_main_loop(
                cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
            )
            save_training_to_csv(training_memory)
    save_model(agent.actor, agent.critic, current_episode - 1)


    # for x in range(20):
    #     print("ass")
    #     # moje scenariusze
    #
    #     junction, agent, start_episode = starting_training()
    #     current_episode = start_episode
    #
    #     for f_id in range(5, 10):
    #         if x < 10:
    #             episodes = 2
    #         else:
    #             episodes = 1
    #         junction, agent, training_memory, current_episode = ppo_main_loop(
    #             cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
    #         )
    #         save_training_to_csv(training_memory)
    #     save_model(agent.actor, agent.critic, current_episode - 1)
    #
    #     for f_id in range(1, 5):
    #         f_id = 1
    #         if x < 10:
    #             episodes = 1
    #         else:
    #             episodes = 2
    #         junction, agent, training_memory, current_episode = ppo_main_loop(
    #             cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
    #         )
    #
    #         save_training_to_csv(training_memory)
    #     save_model(agent.actor, agent.critic, current_episode - 1)
    #
    #     # scenariusze wygenreowane w OSM WebWizard
    #     for f_id in range(5, len(cfg_files2)):
    #         if x > 10:
    #             episodes = 2
    #         else:
    #             episodes = 1
    #         junction, agent, training_memory, current_episode = ppo_main_loop(
    #             cfg_files2, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
    #         )
    #         save_training_to_csv(training_memory)
    #     save_model(agent.actor, agent.critic, current_episode - 1)
    #
    #     junction, agent, start_episode = starting_training()
    #     episodes = 2
    #     f_id = 0
    #     junction, agent, training_memory, current_episode = ppo_main_loop(
    #         cfg_files, f_id, episodes, junction, agent, use_gui=use_gui, start_episode=current_episode
    #     )
    #     save_training_to_csv(training_memory)
    #
    #     # Zapisanie finalnego modelu
    #     if agent is not None:
    #         save_model(agent.actor, agent.critic, current_episode - 1)
    #
    #     print(f"\n{'=' * 50}")
    #     print(f"TRAINING COMPLETED")
    #     print(f"Episodes trained this session: {current_episode - start_episode}")
    #     print(f"Total episodes trained: {current_episode}")
    #     print(f"{'=' * 50}")


if __name__ == "__main__":
    main()