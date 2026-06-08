"""
Kompletna aplikacja GUI dla treningu i porównywania modeli RL w SUMO
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import numpy as np
from pathlib import Path
import queue
import sys

# Importy z twoich plików (z obsługą błędów)
try:
    from DDQN_training_clean import (
        ddqn_main_loop, Junction as DDQNJunction,
        DDQNController, start_sumo, save_model, load_latest_model
    )
    from DDQN_P_T_C import (
        ddqn_main_loop as phase_main_loop,
        Junction as PhaseJunction,
        DDQNController as PhaseDQNController,
        load_latest_model as PhaseLoadLatestModel,
    )
    from comparison import TrafficMetricsEvaluator
    import traci
    DQN_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Uwaga: Nie można zaimportować modułów: {e}")
    DQN_AVAILABLE = False


class GUICallback:
    """Callback do przesyłania metryk do GUI"""

    def __init__(self, metrics_queue=None):
        self.metrics_queue = metrics_queue
        self.enabled = metrics_queue is not None

    def update_metrics(self, step, metrics_dict):
        """Wyślij metryki do GUI"""
        if self.enabled and self.metrics_queue:
            try:
                metrics_dict['step'] = step
                self.metrics_queue.put_nowait(metrics_dict)
            except queue.Full:
                pass




class SUMORLGui:
    """Główna klasa aplikacji GUI"""

    def __init__(self, root):
        self.root = root
        self.root.title("IntersectionRL - środowisko do optymalizacji sterowania ruchem")
        self.root.geometry("900x730")

        # Sprawdź dostępność modułów
        if not DQN_AVAILABLE:
            messagebox.showwarning(
                "Ostrzeżenie",
                "Nie wszystkie moduły są dostępne.\n"
                "Upewnij się, że pliki DQN_training.py, DQN_phases_training.py\n"
                "i comparison.py są w tym samym katalogu."
            )

        # Komunikacja między wątkami
        self.metrics_queue = queue.Queue()

        # Stan symulacji
        self.current_run = None
        self.simulation_thread = None
        self.is_running = False
        self.stop_requested = False

        # Tworzenie interfejsu
        self.create_widgets()
        self.setup_styles()


    def setup_styles(self):
        """Konfiguracja stylów TTK"""
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except:
            pass

        # Niestandardowe style
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'))
        style.configure('Status.TLabel', font=('Arial', 10))
        style.configure('Metric.TLabel', font=('Arial', 10, 'bold'))

    def create_widgets(self):
        """Tworzenie wszystkich elementów GUI"""
        self.run_frame = ttk.Frame(self.root)
        self.run_frame.pack(fill='both', expand=True, padx=10, pady=10)


        """Uruchamianie modelu"""

        # Kontener główny z podziałem
        main_container = ttk.PanedWindow(self.run_frame, orient='horizontal')
        main_container.pack(fill='both', expand=True, padx=5, pady=5)

        # === LEWA STRONA: KONFIGURACJA ===
        left_frame = ttk.Frame(main_container, width=400)
        main_container.add(left_frame, weight=0)

        # Tytuł
        ttk.Label(left_frame, text="⚙️ Konfiguracja Symulacji",
                 style='Title.TLabel').pack(pady=(10, 15))

        # 1. Wybór modelu
        model_frame = ttk.LabelFrame(left_frame, text="Typ Modelu", padding=10)
        model_frame.pack(fill='x', padx=10, pady=5)

        self.model_type = tk.StringVar(value="DDQN")
        ttk.Radiobutton(
            model_frame,
            text="DDQN - Bezpośrednia kontrola świateł",
            variable=self.model_type,
            value="DDQN"
        ).pack(anchor='w', pady=2)

        ttk.Radiobutton(
            model_frame,
            text="DDQN - Kontrola faz sygnalizacji",
            variable=self.model_type,
            value="DDQN_phases"
        ).pack(anchor='w', pady=2)

        ttk.Radiobutton(
            model_frame,
            text="Predefiniowany algortym stałoczasowy",
            variable=self.model_type,
            value="Stałoczasowe"
        ).pack(anchor='w', pady=2)

        # 2. Wizualizacja SUMO
        gui_frame = ttk.LabelFrame(left_frame, text="Wizualizacja", padding=10)
        gui_frame.pack(fill='x', padx=10, pady=5)

        self.use_gui = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            gui_frame,
            text="Pokaż okno SUMO GUI podczas symulacji",
            variable=self.use_gui
        ).pack(anchor='w')

        ttk.Label(
            gui_frame,
            text="(Uwaga: GUI spowalnia symulację)",
            font=('Arial', 8),
            foreground='gray'
        ).pack(anchor='w', pady=(2, 0))

        # 3. Wybór scenariusza
        scenario_frame = ttk.LabelFrame(left_frame, text="Scenariusz SUMO", padding=10)
        scenario_frame.pack(fill='x', padx=10, pady=5)

        ttk.Label(scenario_frame, text="Plik konfiguracyjny (.sumocfg):").pack(anchor='w')

        file_frame = ttk.Frame(scenario_frame)
        file_frame.pack(fill='x', pady=(5, 0))

        self.cfg_file = tk.StringVar()
        cfg_entry = ttk.Entry(file_frame, textvariable=self.cfg_file)
        cfg_entry.pack(side='left', fill='x', expand=True)

        ttk.Button(
            file_frame,
            text="📁",
            width=3,
            command=self.browse_cfg_file
        ).pack(side='right', padx=(5, 0))

        params_frame = ttk.LabelFrame(left_frame, text="Parametry Treningu", padding=10)
        params_frame.pack(fill='x', padx=10, pady=5)

        # wybór liczby epizodów
        ttk.Label(params_frame, text="Liczba epizodów:").pack(anchor='w')
        self.episodes = tk.IntVar(value=1)
        ttk.Spinbox(
            params_frame,
            from_=1,
            to=100,
            textvariable=self.episodes,
            width=10
        ).pack(anchor='w', pady=(2, 0))

        #wybór czy ewaluujemy, czy trenujemy
        ttk.Label(params_frame, text="Tryb działania:").pack(anchor='w')

        self.evaluate = tk.BooleanVar()

        mode_frame = ttk.Frame(params_frame)
        mode_frame.pack(anchor='w', pady=(2, 0))

        ttk.Radiobutton(
            mode_frame,
            text="Trening",
            value=False,
            variable=self.evaluate
        ).pack(side='left', padx=(0, 10))

        ttk.Radiobutton(
            mode_frame,
            text="Ewaluacja",
            value=True,
            variable=self.evaluate
        ).pack(side='left')



        # Przyciski sterowania
        control_frame = ttk.Frame(left_frame)
        control_frame.pack(fill='x', padx=10, pady=15)

        self.run_button = ttk.Button(
            control_frame,
            text="▶️  URUCHOM SYMULACJĘ",
            command=self.run_simulation
        )
        self.run_button.pack(fill='x', pady=2)

        self.stop_button = ttk.Button(
            control_frame,
            text="⏹️  ZATRZYMAJ",
            command=self.stop_simulation,
            state='disabled'
        )
        self.stop_button.pack(fill='x', pady=2)

        # Status
        status_frame = ttk.LabelFrame(left_frame, text="Status", padding=10)
        status_frame.pack(fill='x', padx=10, pady=5)

        self.status_label = ttk.Label(
            status_frame,
            text="✓ Gotowy do uruchomienia",
            foreground='green',
            style='Status.TLabel'
        )
        self.status_label.pack(anchor='w')

        self.progress = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress.pack(fill='x', pady=(5, 0))

        # === PRAWA STRONA: METRYKI ===
        right_frame = ttk.Frame(main_container)
        main_container.add(right_frame, weight=1)

        ttk.Label(right_frame, text="📊 Podsumowanie Modelu",
                  style='Title.TLabel').pack(pady=(10, 15))

        # frame na wykres
        self.summary_plot_frame = ttk.Frame(right_frame)
        self.summary_plot_frame.pack(fill='both', expand=True)

    def show_summary_plot(self, fig):
        """Wstawia wykres do prawego panelu"""
        # usuń poprzedni wykres jeśli był
        for widget in self.summary_plot_frame.winfo_children():
            widget.destroy()

        canvas = FigureCanvasTkAgg(fig, master=self.summary_plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    def browse_cfg_file(self):
        """Wybierz plik konfiguracyjny"""
        filename = filedialog.askopenfilename(
            title="Wybierz plik konfiguracyjny SUMO",
            filetypes=[("SUMO Config", "*.sumocfg"), ("Wszystkie pliki", "*.*")]
        )
        if filename:
            self.cfg_file.set(filename)

    def run_simulation(self):
        """Uruchom symulację"""

        # Walidacja
        if not self.cfg_file.get():
            messagebox.showerror("Błąd", "Wybierz plik konfiguracyjny SUMO!")
            return

        if not os.path.exists(self.cfg_file.get()):
            messagebox.showerror("Błąd", "Plik konfiguracyjny nie istnieje!")
            return

        if not DQN_AVAILABLE:
            messagebox.showerror("Błąd", "Moduły DQN nie są dostępne!")
            return

        # # Zapisz junction_id
        # if self.junction_id.get():
        #     self.save_junction_history(self.junction_id.get())

        # Przygotuj UI
        self.is_running = True
        self.stop_requested = False
        self.run_button.config(state='disabled')
        self.stop_button.config(state='normal')
        self.status_label.config(text="⚙️ Uruchamianie...", foreground='orange')
        self.progress.start()


        # Uruchom w wątku
        self.simulation_thread = threading.Thread(
            target=self._run_simulation_thread,
            daemon=True
        )
        self.simulation_thread.start()

    def _run_simulation_thread(self):
        """Wątek wykonujący symulację"""
        try:
            model_type = self.model_type.get()
            cfg_file = self.cfg_file.get()
            use_gui = self.use_gui.get()
            episodes = self.episodes.get()
            evaluate = self.evaluate.get()


            if evaluate:
                self.root.after(0, lambda: self.status_label.config(
                    text=f"📊 Ewaluacja modelu: {model_type}",
                    foreground='blue'
                ))
            else:
                self.root.after(0, lambda: self.status_label.config(
                    text=f"🚀 Trening modelu: {model_type}",
                    foreground='blue'
                ))


            # Callback dla metryk
            callback = GUICallback(self.metrics_queue)


            # Uruchom odpowiedni model (z wbudowanym callback)
            junction, agent, _, _ = self._run_model_with_callback(
                model_type, cfg_file, episodes, use_gui, callback, evaluate
            )

            # Sukces
            self.root.after(0, lambda: self.status_label.config(
                text="✓ Symulacja zakończona pomyślnie!",
                foreground='green'
            ))

        except Exception as e:
            error_msg = f"Błąd: {str(e)}"
            self.root.after(0, lambda: self.status_label.config(
                text=f"❌ {error_msg}",
                foreground='red'
            ))
            self.root.after(0, lambda: messagebox.showerror(
                "Błąd symulacji",
                f"Wystąpił błąd:\n\n{error_msg}"
            ))

        finally:
            self.is_running = False
            self.root.after(0, lambda: self.run_button.config(state='normal'))
            self.root.after(0, lambda: self.stop_button.config(state='disabled'))
            self.root.after(0, lambda: self.progress.stop())

    def _run_model_with_callback(self, model_type, cfg_file, episodes,
                                  use_gui, callback, evaluate):
        """Uruchom model z integracją callback"""

        # Wrapper dla głównych pętli treningowych z obsługą callback
        if model_type == "DDQN":
            # Zmodyfikowana wersja dqn_main_loop
            return self._run_ddqn(cfg_file, episodes, use_gui, callback, evaluate)
        elif model_type == "Stałoczasowe":
            return self._run_fixed_time(cfg_file, episodes, use_gui, callback)
        else:
            # Zmodyfikowana wersja phase_main_loop
            return self._run_phases(cfg_file, episodes, use_gui, callback, evaluate)

    def _run_ddqn(self, cfg_file, episodes, use_gui, callback, evaluate):
        training_memory = []
        junction = None
        agent = None
        ACTION_INTERVAL = 5
        last_total_waiting_time = None

        for episode in range(episodes):
            start_sumo(gui=use_gui, sumo_cfg_=cfg_file)

            try:
                junction_ids = traci.trafficlight.getIDList()
                if not junction_ids:
                    break

                if junction is None:
                    junction = DDQNJunction(junction_id=junction_ids[0])
                    evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
                    evaluator.reset()

                    state_size = junction.num_action_groups * 2
                    action_size = junction.get_num_actions()
                    agent = DDQNController(state_size=state_size,
                                         action_size=action_size,
                                         evaluation=evaluate)

                    try:
                        loaded_episode = load_latest_model(agent.q_network, agent.target_network,
                                                           path="models_dqn_clean")
                        if loaded_episode > 0:
                            print(f"Załadowano model DDQN z epizodu {loaded_episode}")
                        else:
                            print("Nie znaleziono zapisanego modelu DDQN, rozpoczynam od zera.")
                    except Exception as e:
                        print(f"Błąd podczas wczytywania modelu DDQN: {e}")

                state = junction.get_state()

                current_signal_string = None
                accumulated_reward = 0.0
                action_indices = None
                steps_since_action = 0

                for step in range(3600):
                    if self.stop_requested:
                        break

                    traci.simulationStep()

                    if traci.simulation.getMinExpectedNumber() <= 0:
                        break

                    # --- LOGIKA ACTION_INTERVAL ---
                    if step % ACTION_INTERVAL == 0:
                        if current_signal_string is not None:
                            next_state = junction.get_state()

                            agent.replay_buffer.push(state, action_indices, accumulated_reward,
                                                     next_state, step >= 3599)
                            agent.update_q_network()

                            state = next_state

                        accumulated_reward = 0.0
                        steps_since_action = 0

                        current_signal_string, action_indices = agent.get_action(
                            state, junction, explore=not evaluate
                        )
                        junction.apply_signal_string(current_signal_string)

                    # step_reward = junction.get_reward(step)
                    if last_total_waiting_time is None:
                        step_reward, last_total_waiting_time = junction.get_reward(step, 0)
                    else:
                        step_reward, last_total_waiting_time = junction.get_reward(step, last_total_waiting_time)
                    accumulated_reward += step_reward
                    steps_since_action += 1

                    step_metrics = evaluator.collect_step_metrics()

                    if step % 10 == 0 and step_metrics:
                        callback.update_metrics(step, step_metrics)

                if current_signal_string is not None and steps_since_action > 0:
                    next_state = junction.get_state()
                    agent.replay_buffer.push(state, action_indices, accumulated_reward,
                                             next_state, True)  # Done = True
                    agent.update_q_network()

            finally:
                if traci.isLoaded():
                    traci.close()

        # Zapisz wyniki
        try:
            summary, df = evaluator.save_results(filename_prefix=cfg_file)
            evaluator.print_summary()
            fig, axs = evaluator.plot_metrics()  # lub plot_comparison()
            self.show_summary_plot(fig)
        except Exception as e:
            print(f"Błąd zapisu wyników: {e}")
            pass

        return junction, agent, training_memory, episodes

    def _run_phases(self, cfg_file, episodes, use_gui, callback, evaluate):
        training_memory = []
        junction = None
        agent = None
        ACTION_INTERVAL = 5

        for episode in range(episodes):
            start_sumo(gui=use_gui, sumo_cfg_=cfg_file)

            try:
                junction_ids = traci.trafficlight.getIDList()
                if not junction_ids:
                    break

                if junction is None:
                    junction = PhaseJunction(junction_id=junction_ids[0])
                    evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
                    evaluator.reset()

                    state_size = len(junction.lanes) * 2
                    num_phases = junction.num_phases
                    agent = PhaseDQNController(state_size=state_size,
                                              num_phases=num_phases, evaluation=evaluate)
                    try:
                        loaded_episode = PhaseLoadLatestModel(agent.q_network, agent.target_network, path="models_dqn_phases_clean")
                        if loaded_episode > 0:
                            print(f"Załadowano model fazowy z epizodu {loaded_episode}")
                        else:
                            print("Nie znaleziono zapisanego modelu fazowego.")
                    except Exception as e:
                        print(f"Błąd podczas wczytywania modelu fazowego: {e}")

                # Reset zmiennych na początek epizodu
                state = junction.get_state()
                current_phase_idx = None
                accumulated_reward = 0.0
                steps_since_action = 0
                last_total_waiting_time = None

                for step in range(3600):
                    if self.stop_requested:
                        break

                    traci.simulationStep()

                    if traci.simulation.getMinExpectedNumber() <= 0:
                        break

                    # --- LOGIKA ACTION_INTERVAL ---
                    if step % ACTION_INTERVAL == 0:
                        # Jeśli to nie jest pierwsza decyzja, zapisz poprzednie przejście
                        if current_phase_idx is not None:
                            next_state = junction.get_state()

                            # Zapisz do bufora z zakumulowaną nagrodą
                            agent.replay_buffer.push(state, current_phase_idx, accumulated_reward,
                                                     next_state, step >= 3599)
                            agent.update_q_network()

                            # Zaktualizuj stan
                            state = next_state

                        # Resetuj licznik nagród dla nowego interwału
                        accumulated_reward = 0.0
                        steps_since_action = 0

                        # Wybierz nową akcję
                        # Używamy 'explore=not evaluate', aby wyłączyć eksplorację podczas ewaluacji
                        phase_idx = agent.get_action(state, explore=not evaluate)
                        junction.apply_phase(phase_idx)
                        current_phase_idx = phase_idx

                    # --- ZBIERANIE NAGRÓD (W KAŻDYM KROKU) ---

                    step_reward = junction.get_reward()
                    # if last_total_waiting_time is None:
                    #     step_reward, last_total_waiting_time = junction.get_reward(0)
                    # else:
                    #     step_reward, last_total_waiting_time = junction.get_reward(last_total_waiting_time)
                    accumulated_reward += step_reward
                    steps_since_action += 1

                    # --- METRYKI I CALLBACK ---
                    step_metrics = evaluator.collect_step_metrics()

                    if step % 10 == 0 and step_metrics:
                        callback.update_metrics(step, step_metrics)

                # --- PO ZAKOŃCZENIU PĘTLI ---
                # Zapisz ostatnie przejście, jeśli epizod skończył się "w trakcie" interwału
                if current_phase_idx is not None and steps_since_action > 0:
                    next_state = junction.get_state()
                    agent.replay_buffer.push(state, current_phase_idx, accumulated_reward,
                                             next_state, True)  # Done = True
                    agent.update_q_network()

            finally:
                if traci.isLoaded():
                    traci.close()

                # Zapisz wyniki
            try:
                summary, df = evaluator.save_results(filename_prefix=cfg_file)
                evaluator.print_summary()
                fig, axs = evaluator.plot_metrics()  # lub plot_comparison()
                self.show_summary_plot(fig)
            except Exception as e:
                print(f"Błąd zapisu wyników: {e}")
                pass

            return junction, agent, training_memory, episodes

    def _run_fixed_time(self, cfg_file, episodes, use_gui, callback):

        junction = None
        evaluator = None
        agent = None
        training_memory = []

        MAX_STEPS = 3600

        for episode in range(episodes):
            start_sumo(gui=use_gui, sumo_cfg_=cfg_file)

            try:
                junction_ids = traci.trafficlight.getIDList()
                if not junction_ids:
                    break

                evaluator = TrafficMetricsEvaluator(junction_id=junction_ids[0])
                evaluator.reset()


                print(f"Rozpoczęto epizod {episode + 1}/{episodes} (Sterowanie fazami stałymi)")

                for step in range(MAX_STEPS):
                    if self.stop_requested:
                        break

                    traci.simulationStep()

                    if traci.simulation.getMinExpectedNumber() <= 0 and step > 100:
                        break

                    step_metrics = evaluator.collect_step_metrics()

                    if step % 10 == 0 and step_metrics:
                        callback.update_metrics(step, step_metrics)

            finally:
                if traci.isLoaded():
                    traci.close()

        try:
            # Zapisz wyniki i wygeneruj wykresy dla tej strategii
            summary, df = evaluator.save_results(filename_prefix=f"{cfg_file}_FixedTime")
            evaluator.print_summary()
            fig, axs = evaluator.plot_metrics()
            # Zakładając, że self.show_summary_plot to metoda klasy nadrzędnej
            self.show_summary_plot(fig)
        except Exception as e:
            print(f"Błąd przy zapisywaniu lub wyświetlaniu wyników: {e}")
            pass

        # Zwracamy tylko dane ewaluacyjne, 'agent' i 'junction' nie są tworzone
        return junction, agent, training_memory, episodes

    def stop_simulation(self):
        """Zatrzymaj symulację"""
        if self.is_running:
            self.stop_requested = True
            self.status_label.config(text="⏸️ Zatrzymywanie...", foreground='orange')

def main():
    """Uruchom aplikację GUI"""
    root = tk.Tk()

    # Ustaw ikonę (jeśli dostępna)
    try:
        root.iconbitmap('icon.ico')
    except:
        pass

    # Obsługa zamknięcia
    def on_closing():
        if messagebox.askokcancel("Wyjście", "Czy na pewno chcesz zamknąć aplikację?"):
            root.destroy()
            sys.exit(0)

    root.protocol("WM_DELETE_WINDOW", on_closing)

    # Utwórz aplikację
    app = SUMORLGui(root)

    # Uruchom
    root.mainloop()


if __name__ == "__main__":
    main()