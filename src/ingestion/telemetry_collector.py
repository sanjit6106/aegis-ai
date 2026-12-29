import csv
import time
import psutil

from pathlib import Path
from datetime import datetime, timezone


class TelemetryCollector:

    def __init__(self, interval=5):

        self.interval = interval

        self.output_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / "system_metrics.csv"
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.previous_disk = psutil.disk_io_counters()
        self.previous_network = psutil.net_io_counters()
        self.previous_time = time.monotonic()

        # Initialize CPU measurement
        psutil.cpu_percent(interval=None)

    def collect_metrics(self):

        cpu = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        current_disk = psutil.disk_io_counters()
        current_network = psutil.net_io_counters()
        current_time = time.monotonic()

        elapsed = max(
            current_time - self.previous_time,
            0.001
        )

        metrics = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "cpu_percent": cpu,

            "memory_percent": memory.percent,

            "memory_used_mb": round(
                memory.used / (1024 ** 2), 2
            ),

            "disk_percent": disk.percent,

            "disk_read_bps": round(
                max(0, current_disk.read_bytes
                    - self.previous_disk.read_bytes)
                / elapsed, 2
            ),

            "disk_write_bps": round(
                max(0, current_disk.write_bytes
                    - self.previous_disk.write_bytes)
                / elapsed, 2
            ),

            "network_sent_bps": round(
                max(0, current_network.bytes_sent
                    - self.previous_network.bytes_sent)
                / elapsed, 2
            ),

            "network_recv_bps": round(
                max(0, current_network.bytes_recv
                    - self.previous_network.bytes_recv)
                / elapsed, 2
            ),

            "process_count": len(psutil.pids()),

            "load_avg_1m": round(
                psutil.getloadavg()[0], 2
            )
        }

        self.previous_disk = current_disk
        self.previous_network = current_network
        self.previous_time = current_time

        return metrics

    def save_metrics(self, metrics):

        write_header = (
            not self.output_path.exists()
            or self.output_path.stat().st_size == 0
        )

        with open(
            self.output_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(metrics.keys())
            )

            if write_header:
                writer.writeheader()

            writer.writerow(metrics)

    def start(self):

        print("Aegis AI Telemetry Collector Started")
        print(f"Sampling interval: {self.interval} seconds")
        print(f"Saving to: {self.output_path}")
        print("Press Ctrl+C to stop.\n")

        try:

            while True:

                time.sleep(self.interval)

                metrics = self.collect_metrics()

                self.save_metrics(metrics)

                print(
                    f"CPU: {metrics['cpu_percent']}% | "
                    f"RAM: {metrics['memory_percent']}% | "
                    f"Disk: {metrics['disk_percent']}% | "
                    f"Processes: {metrics['process_count']}"
                )

        except KeyboardInterrupt:

            print("\nTelemetry collection stopped.")


if __name__ == "__main__":

    collector = TelemetryCollector(interval=5)
    collector.start()
