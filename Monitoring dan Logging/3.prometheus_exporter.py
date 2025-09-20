from prometheus_client import start_http_server, Gauge
import psutil
import time

http_requests_total = Gauge('http_requests_total', 'Total HTTP requests')
system_cpu_usage = Gauge('system_cpu_usage', 'CPU usage percentage')
system_ram_usage = Gauge('system_ram_usage', 'RAM usage percentage')

def collect_metrics():
    http_requests_total.set(100)  # Dummy value, replace with real if available
    system_cpu_usage.set(psutil.cpu_percent())
    system_ram_usage.set(psutil.virtual_memory().percent)

if __name__ == "__main__":
    start_http_server(8000)
    while True:
        collect_metrics()
        time.sleep(5)
