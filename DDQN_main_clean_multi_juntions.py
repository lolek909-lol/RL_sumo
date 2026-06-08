from DDQN_training_clean_multi_juntions import *
import winsound
import time
import pandas as pd


def generate_sound():
    frequency = 1000
    duration = 1000
    winsound.Beep(frequency, duration)


def main():
    cfg_files = finding_files()
    print(cfg_files)

    cfg_files2 = finding_files2()
    print(cfg_files2)
    print(len(cfg_files2))

    use_gui = False
    eval_flag = False
    use_gui = True
    eval_flag = True

    current_episode = 0
    start_episode = current_episode
    summaries = []
    episode_rewardss = []

    cfg_files2 = random.sample(cfg_files2, 16)
    print(cfg_files2)
    count = 0

    # --- INITIALIZE SHARED RESOURCES ---
    global_epsilon, global_step_counter, start_episode = starting_training()
    current_episode = start_episode

    # --- INITIALIZE JUNCTIONS AND AGENTS ---
    start_sumo(gui=False, sumo_cfg_=cfg_files2[0])
    junction_ids = traci.trafficlight.getIDList()

    if not junction_ids:
        traci.close()
        print("ERROR: No traffic lights found in simulation")
        return

    print(f"\n{'=' * 50}")
    print(f"Found {len(junction_ids)} junctions: {junction_ids}")
    print(f"{'=' * 50}\n")

    # Create junction objects (one per traffic light)
    junctions_dict = {}
    for junction_id in junction_ids:
        junctions_dict[junction_id] = Junction(junction_id)

    # Create agents (one per junction, all sharing epsilon and step counter)
    agents_dict = {}
    for junction_id in junction_ids:
        junction = junctions_dict[junction_id]
        state_size = junction.num_action_groups * 2
        action_size = junction.get_num_actions()

        agents_dict[junction_id] = DDQNController(
            state_size=state_size,
            action_size=action_size,
            evaluation=False,
            global_epsilon=global_epsilon,
            global_step_counter=global_step_counter
        )

        print(f"Agent for {junction_id}: State Size={state_size}, Action Size={action_size}")

    # Load models if they exist
    if start_episode > 0:
        loaded_episode = load_latest_model(agents_dict)
        if loaded_episode > 0:
            current_episode = loaded_episode
            print(f"\n[LOADED] All agents loaded from episode {loaded_episode}\n")

    traci.close()

    # --- TRAINING LOOP ---
    for z in range(4):
        for f_id in range(len(cfg_files2)):
            if count > 90:
                eval_flag = True

            episodes = 5

            junctions_dict, agents_dict, training_memory, current_episode, episode_rewards, summary, df = ddqn_main_loop(
                junction_ids,
                cfg_files2,
                f_id,
                episodes,
                junctions_dict=junctions_dict,
                agents_dict=agents_dict,
                use_gui=use_gui,
                start_episode=current_episode,
                evaluation=eval_flag,
                global_epsilon=global_epsilon,
                global_step_counter=global_step_counter
            )

            save_training_to_csv(training_memory)
            save_model(agents_dict, current_episode - 1)
            count += 1

            if summary:
                summaries.extend(summary)

            # Average rewards across all junctions
            if episode_rewards:
                avg_reward = np.mean([np.mean(rewards) for rewards in episode_rewards.values()])
                episode_rewardss.append(avg_reward)

        generate_sound()

        print(f"\n{'=' * 50}")
        print(f"TRAINING COMPLETED")
        print(f"Episodes trained this session: {current_episode - start_episode}")
        print(f"Total episodes trained: {current_episode}")
        first_agent = next(iter(agents_dict.values()))
        print(f"Final epsilon: {first_agent.epsilon}")
        print(f"Final global step: {first_agent.global_step_counter['value']}")
        print(f"{'=' * 50}")

    # Save summary
    if summaries:
        pd.DataFrame(summaries).to_csv("training_summary_multi.csv")
    if episode_rewardss:
        pd.DataFrame(episode_rewardss).to_csv("episode_rewards_multi.csv")


if __name__ == "__main__":
    main()