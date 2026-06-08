"""
Traffic Flow Metrics Evaluator
Evaluates traffic light control algorithms using comprehensive traffic flow metrics
"""

import traci
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import json
import os
from datetime import datetime
import csv


class TrafficMetricsEvaluator:
    """
    Evaluator restricted to specific Junction/Lanes only.
    """

    def __init__(self, junction_id):
        self.junction_id = junction_id
        # Get unique lanes (set removes duplicates if SUMO returns multiple links)
        self.lanes = sorted(list(set(traci.trafficlight.getControlledLanes(junction_id))))

        # Metrics storage
        self.metrics_history = []
        self.vehicle_metrics = defaultdict(dict)

        # Aggregated metrics containers
        self.step_metrics = {
            'throughput': [],
            'avg_speed': [],
            'avg_waiting_time': [],
            'queue_length': [],
            'stopped_vehicles': [],
            'avg_travel_time': [],
            'harsh_brakes': [],
            'teleports': [],
            'total_vehicles': [],
            'avg_time_loss': []
        }

        # Track vehicles currently on the junction's lanes to calculate throughput
        self.prev_step_vehicles = set()
        self.vehicles_completed = 0
        self.vehicles_entered_count = 0

    def reset(self):
        """Reset metrics for new episode"""
        self.metrics_history = []
        self.vehicle_metrics = defaultdict(dict)
        self.step_metrics = {key: [] for key in self.step_metrics.keys()}
        self.prev_step_vehicles = set()
        self.vehicles_completed = 0
        self.vehicles_entered_count = 0

    def collect_step_metrics(self):
        """Collect metrics ONLY for vehicles on the controlled lanes"""
        try:
            if not traci.isLoaded():
                return None

            current_time = traci.simulation.getTime()

            # 1. Identify vehicles ONLY on our controlled lanes
            current_junction_vehicles = set()
            for lane in self.lanes:
                # Returns IDs of vehicles on this specific lane
                vehs_on_lane = traci.lane.getLastStepVehicleIDs(lane)
                current_junction_vehicles.update(vehs_on_lane)

            step_data = {
                'time': current_time,
                'total_vehicles': len(current_junction_vehicles),
                'stopped_vehicles': 0,
                'total_speed': 0,
                'total_waiting_time': 0,
                'total_time_loss': 0,
                'harsh_brakes': 0,
                'queue_length': 0,
                'throughput': 0,
                'teleports': 0
            }

            # 2. Track Entries (Local scope)
            # If a vehicle is here now but wasn't tracked before, mark entry time
            for veh_id in current_junction_vehicles:
                if veh_id not in self.vehicle_metrics:
                    self.vehicle_metrics[veh_id] = {
                        'entry_time': current_time,
                        'max_waiting_time': 0,
                        'total_time_loss': 0
                    }
                    self.vehicles_entered_count += 1

            # 3. Process current vehicles
            for veh_id in current_junction_vehicles:
                try:
                    speed = traci.vehicle.getSpeed(veh_id)
                    waiting_time = traci.vehicle.getWaitingTime(veh_id)  # Waiting time on current lane
                    time_loss = traci.vehicle.getTimeLoss(veh_id)

                    step_data['total_speed'] += speed
                    step_data['total_waiting_time'] += waiting_time
                    step_data['total_time_loss'] += time_loss

                    # Stopped vehicles (speed < 0.1 m/s)
                    if speed < 0.1:
                        step_data['stopped_vehicles'] += 1
                        step_data['queue_length'] += 1

                    # Harsh braking detection
                    acc = traci.vehicle.getAcceleration(veh_id)
                    # veh_type = traci.vehicle.getTypeID(veh_id)
                    max_decel = traci.vehicle.getDecel(veh_id)
                    if acc < -1 * max_decel:
                        step_data['harsh_brakes'] += 1

                    # Update persistent vehicle stats
                    self.vehicle_metrics[veh_id].update({
                        'max_waiting_time': max(self.vehicle_metrics[veh_id]['max_waiting_time'], waiting_time),
                        'total_time_loss': time_loss,  # update to latest
                    })

                except traci.exceptions.TraCIException:
                    continue

            # 4. Calculate Throughput (Local Scope)
            # Vehicles that were on our lanes last step, but are NOT this step
            # Note: We must check they didn't just teleport or disappear, but actually moved.
            left_lanes_vehicles = self.prev_step_vehicles - current_junction_vehicles

            # Check global teleports to filter them out of throughput
            global_teleports = set(traci.simulation.getStartingTeleportIDList())

            current_step_throughput = 0

            for veh_id in left_lanes_vehicles:
                if veh_id in global_teleports:
                    step_data['teleports'] += 1
                else:
                    # Vehicle left the lane and didn't teleport -> It crossed the junction
                    current_step_throughput += 1
                    self.vehicles_completed += 1

                    # Calculate "Local Travel Time" (Time spent on incoming lane)
                    if veh_id in self.vehicle_metrics:
                        entry_time = self.vehicle_metrics[veh_id]['entry_time']
                        travel_time = current_time - entry_time
                        self.vehicle_metrics[veh_id]['travel_time'] = travel_time

            step_data['throughput'] = current_step_throughput

            # Update history for next step logic
            self.prev_step_vehicles = current_junction_vehicles

            # 5. Averages
            if step_data['total_vehicles'] > 0:
                step_data['avg_speed'] = step_data['total_speed'] / step_data['total_vehicles']
                step_data['avg_waiting_time'] = step_data['total_waiting_time'] / step_data['total_vehicles']
                step_data['avg_time_loss'] = step_data['total_time_loss'] / step_data['total_vehicles']
            else:
                step_data['avg_speed'] = 0
                step_data['avg_waiting_time'] = 0
                step_data['avg_time_loss'] = 0

            # Store step metrics
            self.metrics_history.append(step_data)

            # Update aggregated lists
            self.step_metrics['throughput'].append(step_data['throughput'])
            self.step_metrics['avg_speed'].append(step_data['avg_speed'])
            self.step_metrics['avg_waiting_time'].append(step_data['avg_waiting_time'])
            self.step_metrics['queue_length'].append(step_data['queue_length'])
            self.step_metrics['stopped_vehicles'].append(step_data['stopped_vehicles'])
            self.step_metrics['harsh_brakes'].append(step_data['harsh_brakes'])
            self.step_metrics['teleports'].append(step_data['teleports'])
            self.step_metrics['total_vehicles'].append(step_data['total_vehicles'])
            self.step_metrics['avg_time_loss'].append(step_data['avg_time_loss'])

            return step_data

        except Exception as e:
            print(f"Error collecting metrics: {e}")
            return None

    # ... [Keep calculate_episode_summary, save_results, plot_metrics, etc. as they are] ...
    # They will naturally use the new, locally-scoped data stored in self.metrics_history

    def calculate_episode_summary(self):
        """Calculate summary statistics for the episode (Using local counts)"""
        if not self.metrics_history:
            return None

        # Calculate travel times for completed vehicles
        travel_times = [
            v['travel_time'] for v in self.vehicle_metrics.values()
            if 'travel_time' in v
        ]

        summary = {
            # Throughput metrics (Local)
            'total_vehicles_entered': self.vehicles_entered_count,
            'total_vehicles_completed': self.vehicles_completed,
            'completion_rate': self.vehicles_completed / self.vehicles_entered_count if self.vehicles_entered_count > 0 else 0,
            'avg_throughput_per_minute': self.vehicles_completed / (
                        len(self.metrics_history) / 60) if self.metrics_history else 0,

            # Speed metrics
            'avg_speed': np.mean(self.step_metrics['avg_speed']),
            'min_speed': np.min(self.step_metrics['avg_speed']) if self.step_metrics['avg_speed'] else 0,
            'max_speed': np.max(self.step_metrics['avg_speed']) if self.step_metrics['avg_speed'] else 0,
            'speed_std': np.std(self.step_metrics['avg_speed']) if self.step_metrics['avg_speed'] else 0,

            # Waiting time metrics
            'avg_waiting_time': np.mean(self.step_metrics['avg_waiting_time']),
            'max_waiting_time': np.max(self.step_metrics['avg_waiting_time']) if self.step_metrics[
                'avg_waiting_time'] else 0,
            'waiting_time_std': np.std(self.step_metrics['avg_waiting_time']) if self.step_metrics[
                'avg_waiting_time'] else 0,

            # Queue metrics
            'avg_queue_length': np.mean(self.step_metrics['queue_length']),
            'max_queue_length': np.max(self.step_metrics['queue_length']) if self.step_metrics['queue_length'] else 0,
            'avg_stopped_vehicles': np.mean(self.step_metrics['stopped_vehicles']),

            # Travel time metrics (Local Scope: Entry of lane -> Exit of lane)
            'avg_travel_time': np.mean(travel_times) if travel_times else 0,
            'min_travel_time': np.min(travel_times) if travel_times else 0,
            'max_travel_time': np.max(travel_times) if travel_times else 0,
            'travel_time_std': np.std(travel_times) if travel_times else 0,



            # Safety metrics
            'total_harsh_brakes': np.sum(self.step_metrics['harsh_brakes']),
            'harsh_brakes_per_vehicle': np.sum(self.step_metrics[
                                                   'harsh_brakes']) / self.vehicles_entered_count if self.vehicles_entered_count > 0 else 0,
            'total_teleports': np.sum(self.step_metrics['teleports']),

            # Efficiency metrics
            'avg_vehicles_in_network': np.mean(self.step_metrics['total_vehicles']),
            'max_vehicles_in_network': np.max(self.step_metrics['total_vehicles']) if self.step_metrics[
                'total_vehicles'] else 0,

            # Simulation info
            'simulation_duration': len(self.metrics_history),
            'simulation_time': self.metrics_history[-1]['time'] if self.metrics_history else 0
        }

        # Calculate composite scores
        summary['efficiency_score'] = self._calculate_efficiency_score(summary)
        summary['safety_score'] = self._calculate_safety_score(summary)
        summary['comfort_score'] = self._calculate_comfort_score(summary)
        summary['overall_score'] = (summary['efficiency_score'] + summary['safety_score'] + summary[
            'comfort_score']) / 3

        return summary

    def _calculate_efficiency_score(self, summary):
        throughput_score = min(summary['completion_rate'] * 100, 100)
        speed_score = min((summary['avg_speed'] / 13.89) * 100, 100)
        teleport_penalty = min(summary['total_teleports'] * 5, 35)
        eff_score = throughput_score * 0.4 + speed_score * 0.6  - teleport_penalty
        return np.clip(eff_score, 0, 100)

    def _calculate_safety_score(self, summary):
        harsh_brake_penalty = min(summary['harsh_brakes_per_vehicle'] * 1000, 100)
        return max(0, 100 - harsh_brake_penalty)

    def _calculate_comfort_score(self, summary):
        speed_stability = max(0, 100 - summary['speed_std'] * 10)
        waiting_comfort = max(0, 100 - summary['avg_waiting_time'] * 3)
        queue_comfort = max(0, 100 - summary['avg_queue_length'] * 3)
        return (speed_stability * 0.2 + waiting_comfort * 0.5 + queue_comfort * 0.3)

    def save_results(self, filename_prefix="evaluation", output_dir="evaluation_results"):
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary = self.calculate_episode_summary()
        if summary:
            summary_file = os.path.join(output_dir, f"{filename_prefix}_summary_{timestamp}.json")
            with open(summary_file, 'w') as f:
                json.dump(json.loads(json.dumps(summary, default=lambda x: int(x) if isinstance(x, np.int64) else float(
                    x) if isinstance(x, np.float64) else str(x) if isinstance(x, (np.ndarray, np.generic)) else x)), f,
                          indent=4)
        df = pd.DataFrame(self.metrics_history)
        csv_file = os.path.join(output_dir, f"{filename_prefix}_detailed_{timestamp}.csv")
        df.to_csv(csv_file, index=False)
        return summary, df

    def plot_metrics(self, save_path=None):
        """Create comprehensive visualization of metrics"""
        if not self.metrics_history:
            print("Brak metryk do wyświetlenia")
            return None, None

        df = pd.DataFrame(self.metrics_history)\
        # wielkość okna dla średniej kroczącej
        window_size = max(5, int(len(df) * 0.05))

        # Obliczanie średnich kroczących
        df['speed_ma'] = df['avg_speed'].rolling(window=window_size, min_periods=1).mean()
        df['wait_ma'] = df['avg_waiting_time'].rolling(window=window_size, min_periods=1).mean()
        df['veh_ma'] = df['total_vehicles'].rolling(window=window_size, min_periods=1).mean()
        df['queue_ma'] = df['queue_length'].rolling(window=window_size, min_periods=1).mean()

        # Używamy GridSpec do zdefiniowania siatki 3x2, ale łączymy dolne komórki
        fig = plt.figure(figsize=(12, 8))  # Zwiększenie rozmiaru dla lepszej czytelności
        gs = fig.add_gridspec(3, 2)

        # Definicja 4 mniejszych wykresów (2 w górze, 2 w środku)
        ax00 = fig.add_subplot(gs[0, 0])
        ax01 = fig.add_subplot(gs[0, 1])
        ax10 = fig.add_subplot(gs[1, 0])
        ax11 = fig.add_subplot(gs[1, 1])

        # Definicja dużego wykresu zajmującego całą dolną szerokość (colspan=2)
        ax2 = fig.add_subplot(gs[2, :])

        fig.suptitle(f'Metryki oceniające przepływ ruchu na skrzyżowaniu', fontsize=16,
                     fontweight='bold')

        # --- GÓRNE WYKRESY ---

        # 1. Przeciętna prędkość (ax00)
        srednia_predkosc = df['avg_speed'].mean()
        ax00.plot(df['time'], df['speed_ma'], color='blue', label=f'Średnia krocząca, śr. całkowita {srednia_predkosc:.2f} m/s')
        ax00.plot(df['time'], df['avg_speed'], color='blue', linewidth=0.25, alpha=0.2)
        ax00.set_title('Przeciętna prędkość')
        ax00.set_ylabel('Prędkość (m/s)')
        ax00.set_xlabel('Czas symulacji (s)', loc='left')
        ax00.grid(True, alpha=0.3)
        ax00.legend(loc='upper right', fontsize='small', frameon=True)

        # 2. Przeciętny czas czekania (ax01)
        sredni_czas_czekania = df['avg_waiting_time'].mean()
        ax01.plot(df['time'], df['wait_ma'], color = 'red', linewidth=1, label=f'Średnia krocząca, śr. całkowita {sredni_czas_czekania:.2f} s')
        ax01.plot(df['time'], df['avg_waiting_time'], color='red', linewidth=0.25, alpha=0.2)
        ax01.set_title('Przeciętny czas czekania')
        ax01.set_ylabel('Czas oczekiwania (s)')
        ax01.set_xlabel('Czas symulacji (s)', loc='left')
        ax01.grid(True, alpha=0.3)
        ax01.legend(loc='upper right', fontsize='small', frameon=True)


        # --- ŚRODKOWE WYKRESY ---

        # 3. Ilość pojazdów na skrzyżowaniu (ax10)
        srednia_ilosc_pojazdow = df['total_vehicles'].mean()
        ax10.plot(df['time'], df['veh_ma'], color='green', linewidth=1, label=f'Średnia krocząca, śr. całkowita {srednia_ilosc_pojazdow:.2f} pojazdów')
        ax10.plot(df['time'], df['total_vehicles'], color='green', linewidth=0.25, alpha=0.2)
        ax10.set_title('Ilość pojazdów na skrzyżowaniu', loc='right')
        ax10.set_ylabel('Ilość pojazdów')
        ax10.set_xlabel('Czas symulacji (s)')
        ax10.grid(True, alpha=0.3)
        ax10.legend(loc='upper right', fontsize='small', frameon=True)


        # 4. Sumaryczna długość kolejek (ax11)
        srednia_kolejka = df['queue_length'].mean()
        ax11.plot(df['time'], df['queue_ma'], color='orange', linewidth=1, label=f'Średnia krocząca, śr. całkowita {srednia_kolejka:.2f} pojazdów')
        ax11.plot(df['time'], df['queue_length'], color='orange', linewidth=0.25, alpha=0.2)
        ax11.set_title('Sumaryczna długość kolejek', loc='right')
        ax11.set_ylabel('Ilość zatrzymanych pojadów')
        ax11.set_xlabel('Czas symulacji (s)')
        ax11.grid(True, alpha=0.3)
        ax11.legend(loc='upper right', fontsize='small', frameon=True)


        # --- DOLNY, ZESPOLONY WYKRES (WYNIKI) ---

        summary = self.calculate_episode_summary()
        if summary:
            scores = [
                summary['efficiency_score'],
                summary['safety_score'],
                summary['comfort_score'],
                summary['overall_score']
            ]
            labels = ['Wydajność', 'Bezpieczeństwo', 'Komfort', 'Średnia ocena']
            colors_bar = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']

            # Rysowanie na ax2
            bars = ax2.bar(labels, scores, color=colors_bar)
            ax2.set_title('Wyniki za dany epizod (0-100)', fontsize=14)
            ax2.set_ylabel('Wynik (0-100)')
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.3, axis='y')

            # Dodanie etykiet wartości na słupkach
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{height:.1f}',
                         ha='center', va='bottom', fontweight='bold')

        # Usunięcie starych odwołań i dostosowanie układu
        plt.tight_layout()
        plt.subplots_adjust(top=0.92, hspace=0.3)  # Dostosowanie odstępów

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        # plt.show() # Odkomentować jeśli potrzebne jest wyświetlanie
        return fig, [ax00, ax01, ax10, ax11, ax2]

    def print_summary(self):
        summary = self.calculate_episode_summary()
        if not summary:
            return
        print(f"\n{'=' * 70}\nTRAFFIC FLOW METRICS (Junction: {self.junction_id})\n{'=' * 70}")
        # (Rest of print statements can remain identical to your original code)
        print(f"  Completion Rate:               {summary['completion_rate']:>9.2%}")
        print(f"  Throughput (veh/min):          {summary['avg_throughput_per_minute']:>10.2f}")
        print(f"  Avg Speed:                     {summary['avg_speed']:>10.2f} m/s")
        print(f"  Avg Waiting Time:              {summary['avg_waiting_time']:>10.2f} s")
        print(f"  Avg Queue Length:              {summary['avg_queue_length']:>10.2f}")
        print(f"  Overall Score:                 {summary['overall_score']:>10.2f}")
        print("=" * 70 + "\n")

        print("\n" + "=" * 70)
        print("TRAFFIC FLOW METRICS EVALUATION SUMMARY")
        print("=" * 70)

        print(f"\n{'THROUGHPUT & COMPLETION':-^70}")
        print(f"  Total Vehicles Entered:        {summary['total_vehicles_entered']:>10}")
        print(f"  Total Vehicles Completed:      {summary['total_vehicles_completed']:>10}")
        print(f"  Completion Rate:               {summary['completion_rate']:>9.2%}")
        print(f"  Throughput (vehicles/min):     {summary['avg_throughput_per_minute']:>10.2f}")

        print(f"\n{'SPEED METRICS':-^70}")
        print(f"  Average Speed:                 {summary['avg_speed']:>10.2f} m/s")
        print(f"  Speed Range:                   {summary['min_speed']:>10.2f} - {summary['max_speed']:.2f} m/s")
        print(f"  Speed Std Dev:                 {summary['speed_std']:>10.2f}")

        print(f"\n{'WAITING TIME METRICS':-^70}")
        print(f"  Average Waiting Time:          {summary['avg_waiting_time']:>10.2f} s")
        print(f"  Max Waiting Time:              {summary['max_waiting_time']:>10.2f} s")
        print(f"  Waiting Time Std Dev:          {summary['waiting_time_std']:>10.2f}")

        print(f"\n{'QUEUE METRICS':-^70}")
        print(f"  Average Queue Length:          {summary['avg_queue_length']:>10.2f}")
        print(f"  Max Queue Length:              {summary['max_queue_length']:>10.2f}")
        print(f"  Average Stopped Vehicles:      {summary['avg_stopped_vehicles']:>10.2f}")

        print(f"\n{'TRAVEL TIME METRICS':-^70}")
        print(f"  Average Travel Time:           {summary['avg_travel_time']:>10.2f} s")
        print(
            f"  Travel Time Range:             {summary['min_travel_time']:>10.2f} - {summary['max_travel_time']:.2f} s")
        print(f"  Travel Time Std Dev:           {summary['travel_time_std']:>10.2f}")


        print(f"\n{'SAFETY METRICS':-^70}")
        print(f"  Total Harsh Brakes:            {summary['total_harsh_brakes']:>10.0f}")
        print(f"  Harsh Brakes per Vehicle:      {summary['harsh_brakes_per_vehicle']:>10.2f}")
        print(f"  Total Teleports:               {summary['total_teleports']:>10.0f}")

        print(f"\n{'PERFORMANCE SCORES (0-100)':-^70}")
        print(f"  Efficiency Score:              {summary['efficiency_score']:>10.2f}")
        print(f"  Safety Score:                  {summary['safety_score']:>10.2f}")
        print(f"  Comfort Score:                 {summary['comfort_score']:>10.2f}")
        print(f"  {'Overall Score:':30} {summary['overall_score']:>10.2f}")

        print("\n" + "=" * 70 + "\n")







