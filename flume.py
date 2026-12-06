import base64
import json
import os
import time
from datetime import datetime
import requests
from typing import List #for python pre 3.9
from simple_mqtt import publish_mqtt_raw

# --- Configuration ---
from secrets import FLUME_CLIENT_ID, FLUME_CLIENT_SECRET, FLUME_USERNAME, FLUME_PASSWORD
TOKEN_FILE = "flume_tokens.json"
ALERT_FILE = "flume_alert.json"
BASE_URL = "https://api.flumewater.com"


def is_token_expired(access_token: str, buffer_seconds: int = 300) -> bool:
    """Decode the JWT payload to check if the token is expired (or expiring soon)."""
    payload_b64 = access_token.split(".")[1]
    payload_b64 += "=" * (-len(payload_b64) % 4)  # Fix base64 padding
    payload = json.loads(base64.urlsafe_b64decode(payload_b64))
    return time.time() >= (payload["exp"] - buffer_seconds)


def save_tokens(token_data: dict) -> None:
    with open(TOKEN_FILE, "w") as f:
        json.dump(token_data, f)

# https://flumetech.readme.io/reference/get-tokens
def login() -> dict:
    """Initial OAuth login using password grant."""
    resp = requests.post(
        f"{BASE_URL}/oauth/token",
        json={
            "grant_type": "password",
            "client_id": FLUME_CLIENT_ID,
            "client_secret": FLUME_CLIENT_SECRET,
            "username": FLUME_USERNAME,
            "password": FLUME_PASSWORD,
        },
    )
    resp.raise_for_status()
    token_data = resp.json()["data"][0]
    save_tokens(token_data)
    return token_data

# https://flumetech.readme.io/reference/refresh-access-token
def refresh_tokens(refresh_token: str) -> dict:
    """Refresh an expired access token using the refresh_token grant."""
    resp = requests.post(
        f"{BASE_URL}/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": FLUME_CLIENT_ID,
            "client_secret": FLUME_CLIENT_SECRET,
        },
    )
    resp.raise_for_status()
    token_data = resp.json()["data"][0]
    save_tokens(token_data)
    return token_data

def get_valid_access_token() -> str:
    """Load saved tokens, refreshing or logging in as needed."""
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "r") as f:
            tokens = json.load(f)

        if not is_token_expired(tokens["access_token"]):
            return tokens["access_token"]

        try:
            tokens = refresh_tokens(tokens["refresh_token"])
            return tokens["access_token"]
        except requests.HTTPError:
            # Refresh token may also be expired; fall back to full login
            pass

    return login()["access_token"]

# https://flumetech.readme.io/reference/get-a-users-devices
def get_sensor_devices(headers: dict) -> List[dict]:
    """Fetch only type=2 (water sensor) devices."""
    resp = requests.get(
        f"{BASE_URL}/me/devices",
        headers=headers,
        params={"type": 2},
    )
    resp.raise_for_status()
    return resp.json()["data"]

# https://flumetech.readme.io/reference/query-a-user-device
def get_today_usage(device_id: str, headers: dict) -> List[dict]:
    """Query hourly water usage for today for a single sensor."""
    today = datetime.now().strftime("%Y-%m-%d")
    payload = {
        "queries": [
            {
                "request_id": "today_usage",
                "bucket": "HR",
                "since_datetime": f"{today} 00:00:00",
                "until_datetime": f"{today} 23:59:59",
            }
        ]
    }
    resp = requests.post(
        f"{BASE_URL}/me/devices/{device_id}/query",
        headers=headers,
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["today_usage"]

# https://flumetech.readme.io/reference/fetch-user-usage-alerts
def get_last_alert(headers: dict) -> List[dict]:
    resp = requests.get(
        f"{BASE_URL}/me/usage-alerts",
        headers=headers,
        params={
            "limit": 1, 
            "offset": 0, 
            "sort_field": "triggered_datetime", 
            "sort_direction": "DESC"
        },
    )
    resp.raise_for_status()
    return resp.json()["data"]

def list_sensor_usage(headers: dict): #not used
    sensors = get_sensor_devices(headers)
    print(f"Found {len(sensors)} water sensor(s).\n")

    for sensor in sensors:
        device_id = sensor["id"]
        print(f"=== Sensor {device_id} (Battery: {sensor.get('battery_level', 'unknown')}) ===")

        usage_entries = get_today_usage(device_id, headers)
        for entry in usage_entries:
            if entry["value"] > 0:  # Skip zero-usage hours for cleaner output
                print(f"  {entry['datetime']}: {entry['value']:.2f} gallons")
        print()


def main():
    access_token = get_valid_access_token()
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    last_alert = get_last_alert(headers)
    if not last_alert:
        print("No alerts found.\n")
        return
    id = last_alert[0]["id"]
    print(f"Last alert id: {id}")
    if os.path.exists(ALERT_FILE):
        with open(ALERT_FILE, "r") as f:
            tokens = json.load(f)
        # print(json.dumps(tokens, indent=2))
        if tokens.get("id") == id:
            print("No new alerts")
            return
    with open(ALERT_FILE, "w") as f:
        json.dump(last_alert[0], f)
    print(f"New alert: {last_alert[0]}\n")
    publish_mqtt_raw("sensors/water", last_alert[0].get("event_rule_name"))
    return


if __name__ == "__main__":
    main()
