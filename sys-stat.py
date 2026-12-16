#!/usr/bin/env python3
import psutil
import shutil
import subprocess
import argparse
import socket
import json
import sys

# --- Configuration ---
STORAGE_PATH = "/mnt/ssd_data"
DEVICE_NAME = socket.gethostname()  # e.g., "aaeon-desktop" (or hardcode e.g. "boxer-8221")

# Alert Thresholds
THRESHOLDS = {
    "min_ram_pct": 15,      # Alert if free RAM drops below 15%
    "min_os_pct": 10,       # Alert if OS eMMC free space drops below 10%
    "min_sd_pct": 10,       # Alert if external storage free space drops below 10%
    "max_cpu_pct": 90,      # Alert if CPU load exceeds 90%
    "max_temp_f": 175,      # Alert if core temp exceeds 175°F (~80°C)
}

def get_failed_services():
    res = subprocess.run(
        ["systemctl", "--failed", "--plain", "--no-legend"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True
    )
    failed = []
    for line in res.stdout.strip().splitlines():
        if line.strip():
            failed.append(line.split()[0])
    return failed

def format_unit_for_speech(unit_name):
    clean = unit_name[:-8] if unit_name.endswith(".service") else unit_name
    return clean.replace("-", " ").replace("_", " ").replace(".", " ")

def collect_metrics():
    # RAM
    ram = psutil.virtual_memory()
    ram_mb = int(ram.available // (1024 * 1024))
    ram_pct = int(100 - ram.percent)

    # Disk - OS
    os_disk = shutil.disk_usage("/")
    os_gb = int(os_disk.free // (1024**3))
    os_pct = int((os_disk.free / os_disk.total) * 100)

    # Disk - External Storage
    sd_disk = shutil.disk_usage(STORAGE_PATH)
    sd_gb = int(sd_disk.free // (1024**3))
    sd_pct = int((sd_disk.free / sd_disk.total) * 100)

    # CPU & Temp
    cpu_load = int(psutil.cpu_percent(interval=0.5))
    temps = psutil.sensors_temperatures()
    core_temp_c = 0
    for zone in ['thermal-fan-est', 'CPU-therm', 'cpu_thermal']:
        if zone in temps:
            core_temp_c = temps[zone][0].current
            break
    # Convert C to F
    core_temp_f = int((core_temp_c * 9/5) + 32)

    # Services
    failed_services = get_failed_services()

    return {
        "ram_mb": ram_mb,
        "ram_pct": ram_pct,
        "os_gb": os_gb,
        "os_pct": os_pct,
        "sd_gb": sd_gb,
        "sd_pct": sd_pct,
        "cpu_pct": cpu_load,
        "temp_f": core_temp_f,
        "failed_services": failed_services,
    }

def evaluate_alerts(m):
    alerts = {}
    if m["ram_pct"] < THRESHOLDS["min_ram_pct"]:
        alerts["ram"] = f"Low RAM: {m['ram_pct']}% ({m['ram_mb']}MB free)"
    if m["os_pct"] < THRESHOLDS["min_os_pct"]:
        alerts["os_disk"] = f"Low OS disk space: {m['os_pct']}% ({m['os_gb']}GB free)"
    if m["sd_pct"] < THRESHOLDS["min_sd_pct"]:
        alerts["sd_disk"] = f"Low external disk space: {m['sd_pct']}% ({m['sd_gb']}GB free)"
    if m["cpu_pct"] > THRESHOLDS["max_cpu_pct"]:
        alerts["cpu"] = f"High CPU load: {m['cpu_pct']}%"
    if m["temp_f"] > THRESHOLDS["max_temp_f"]:
        alerts["temp"] = f"High core temperature: {m['temp_f']}°F"
    if m["failed_services"]:
        alerts["services"] = f"Failed services: {', '.join(m['failed_services'])}"
    return alerts

def publish_mqtt(metrics, alerts):
    try:
        from simple_mqtt import publish_mqtt_raw
    except ImportError:
        print("Error: simple_mqtt.py not found.", file=sys.stderr)
        return

    # 1. Publish full status JSON to status/<name>
    status_topic = f"status/{DEVICE_NAME}"
    publish_mqtt_raw(status_topic, json.dumps(metrics))

    # 2. Publish alert/<name> only if something is unhealthy
    for alert_key, alert_msg in alerts.items():
        alert_topic = f"alert/{DEVICE_NAME}/{alert_key}"
        publish_mqtt_raw(alert_topic, alert_msg)

def format_console(m, alerts):
    svc_str = "SERVICES: ALL OK" if not m["failed_services"] else f"FAILED: [{', '.join(m['failed_services'])}]"
    base = (
        f"SYS STATS: RAM: {m['ram_pct']}% ({m['ram_mb']}MB) | "
        f"OS: {m['os_pct']}% ({m['os_gb']}GB) | SD: {m['sd_pct']}% ({m['sd_gb']}GB) | "
        f"CPU: {m['cpu_pct']}% | TEMP: {m['temp_f']}°F | {svc_str}"
    )
    if alerts:
        base += f" | ALERTS: {len(alerts)}"
    return base

def format_speech(m):
    if not m["failed_services"]:
        svc_speech = "All services are running normally."
    else:
        spoken_names = [format_unit_for_speech(u) for u in m["failed_services"]]
        noun = "service has" if len(m["failed_services"]) == 1 else "services have"
        svc_speech = f"Warning: the following {noun} failed: {', '.join(spoken_names)}."

    return (
        f"System Status. Available ram is {m['ram_mb']} megabytes, which is {m['ram_pct']} percent free. "
        f"O.S. drive is {m['os_pct']} percent free with {m['os_gb']} gigabytes remaining. "
        f"S.D. card is {m['sd_pct']} percent free with {m['sd_gb']} gigabytes remaining. "
        f"Average cpu load is {m['cpu_pct']} percent. "
        f"Core temperature is {m['temp_f']} degrees Fahrenheit. "
        f"{svc_speech}"
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--say", action="store_true", help="Speak the output via Piper TTS")
    parser.add_argument("-m", "--mqtt", action="store_true", help="Publish status and alerts via MQTT")
    args = parser.parse_args()

    metrics = collect_metrics()
    alerts = evaluate_alerts(metrics)

    # Always print to console unless you prefer silent cron runs
    print(format_console(metrics, alerts))

    if args.mqtt:
        publish_mqtt(metrics, alerts)

    if args.say:
        try:
            from speak import BoxerTTS
            tts = BoxerTTS()
            tts.say(format_speech(metrics))
        except ImportError:
            print("Error: speak.py not found.", file=sys.stderr)
