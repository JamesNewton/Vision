# Vision
Just some experiments with local vision (e.g. no cloud dependencies)

## Setup
An Aaeon Boxer B (specifically a BOXER-8221AI-B1-1111) with an extra many GB SDcard to provide additional storage. 
These little units are available for next to nothing today, used or "new old stock". They have:
- 4 GB RAM, 2GB Swap (which removes most of the memory limits that plague stock Nanos)
- 16 GB of internal eMMC (which is almost completely used with the stock OS install)
- Quad core ARM A57 Processor
- NVIDIA Jetson nano GPU, etc...

The manual has been available at:
https://newdata.aaeon.com.tw/download/MANUAL/BOXER-8221AI%20Manual%201st%20Ed.pdf

Because there is so little space available on the internal drive, even installed software like docker needs to use the sdcard
and it needs to automount. Make a perminant mount point:
<br>`sudo mkdir -p /mnt/sdcard`
<br> use 
<br>`sudo blkid`
<br> to find the UUID of the sdcard
<br>`sudo nano /etc/fstab`
<br> and add
<br>`UUID=<sdcard UUID>  /mnt/sdcard  ext4  defaults  0  2`
<br> then save that and restart or continue with
<br>`sudo mount -a`
<br>`sudo nano /etc/docker/daemon.json`
<br> add `"data-root": "/mnt/sdcard/docker-data"`
<br> and restart with
<br>`sudo systemctl restart docker`

 I also backed up the boxer OS just incase it got fried:
<br>`sudo dd if=/dev/mmcblk0 of=/media/your_user/USB_NAME/boxer_backup.img bs=4M status=progress`

<br> The dustynv docker container is the basis for all the installed libraries.
<br>`sudo docker pull dustynv/jetson-inference:r32.4.3`

To resolve an error with mobilenet not being found, we download it manually 
```
mkdir -p /mnt/sdcard/networks
cd /mnt/sdcard/networks
wget https://github.com/dusty-nv/jetson-inference/releases/download/model-mirror-190618/SSD-Mobilenet-v2.tar.gz
tar -zxvf SSD-Mobilenet-v2.tar.gz
```
Run with:
```
xhost + #permission to show a local camera preview
sudo docker run --runtime nvidia -it --rm \
    --network host \
    -e DISPLAY=:0 \
    -e TZ=America/Los_Angeles \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v /mnt/sdcard:/mnt/sdcard \
    dustynv/jetson-inference:r32.4.3

export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
cd /mnt/sdcard
pip install requests # required for tasmota support
python3 <whicever>.py
```
Change the TZ to your time zone code as needed. This line is only needed for the multi_sentry.py to support the time limits using the local time vs UTC.

## Code
The focus of the code is to run efficiently with low energy use by NOT just running compute intensive things like image recognition on every frame, and by reducing the frame rate to just a few per second. Instead, it uses simple OpenCV methods for frame subtraction to detect motion, and *then* do the fancy stuff when there is a reason for it.

- `smart_sentry.py` basic code to read out an old standard video stream and process 1 frame in n from that. 
- `slow_sentry.py` switches to single image captures at a much slower rate, which still works just fine.
- `check_coup_door.py` is an attempt to use a camera to check if a door is open by comparing the brightness of the door area with the surrounding area of the same color. 
- `radmon.py` isn't vision related. It just interfaces with a radiation monitor to integrate that data.
- `multi-sentry.py` supports multiple cameras, including more modern streaming only units like the topo (and automatically re-connects if the feed freezes), white still limiting processing via customizable "ROI" (Region Of Interest) and time of day limits including offsets from sunrise or sunset, which are estimated via lat / lon. It also supports a tasmota device to ring a doorbell or flash a light when a person is seen. It also writes out a file to trigger a notification via a <a href="https://github.com/JamesNewton/MagicLand">web server script</a>.



## Docker Image
A new docker image can be produced by building a Docker file. For example:
```bash
cd /mnt/sdcard
mkdir docker-build
cd docker-build
nano Docker
```
and the file could contain:
```
# start with the orignal downloaded image:
FROM dustynv/jetson-inference:r32.4.3

# Install requests
# Use 'python3 -m pip' to silence the wrapper warnings
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install requests

# Set the LD_PRELOAD variable permanently
ENV LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1

# Set working directory
WORKDIR /mnt/sdcard
```
Save that (Ctrl-X, Y, Enter) and then build the new image:
```bash
sudo docker build -t boxer-vision-image .
```
Note the "." at the end. This takes a LONG time. 

Run (notice you don't need to type the export command anymore)
```
xhost + #permission to show a local camera preview
sudo docker run --runtime nvidia -it --rm \
    --network host \
    -e DISPLAY=:0 \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v /mnt/sdcard:/mnt/sdcard \
    boxer-vision-image

```
And then run whichever Python script you like.

## Locale
By default, the dates, times, numbers, are all shown in an asian font. To return this to english numbers, it should have been possible to do a 
```bash
sudo update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
```
You must reboot to see the change. But that didn't seem to work for me. Type `locale` to check. I ended up doing:

```bash
sudo locale-gen en_US.UTF-8
sudo update-locale LANG=en_US.UTF-8
echo "LANG=en_US.UTF-8" | sudo tee /etc/default/locale
echo "LC_ALL=en_US.UTF-8" | sudo tee -a /etc/default/locale
```
You must reboot to see the change.

## Cameras

The setup for available cameras is built into the smart_sentry.py file and is described there. For example:
```py
# --- CAMERA DEFINITIONS ---
# 1. Linksys (HTTP Snapshot Mode)
CAM1_CONFIG = {
    "name": "FrontDoor",
    "type": "http",
    "url": "http://192.168.1.112/img/snapshot.cgi",
    "motion_threshold": 800,
    "alpha": 0.2,

    # Use ['motion'] for simple motion detection (No AI).
    # Use ['person', 'dog'] to run AI and only alert on those objects.
    "alarm_class": ['person'],
    # Active from (24h format HH;mm)
    "start_time": "00:00",
    "end_time": "23:59",

    # ROI: Region of Interest (x, y, width, height)
    # The AI will ONLY process this box. 
    "roi": None # Full frame
}

# 2. Tapo C120 (RTSP Stream 2 Mode)
CAM2_CONFIG = {
    "name": "Chickens",
    "type": "rtsp",
    "url": "rtsp://username:password@192.168.1.102:554/stream2",
    "motion_threshold": 1200, 
    "alpha": 0.3,
    
    "alarm_class": ['motion'], # Just look for movement (e.g. at night)
    
    "start_time": "sunset-00:30", # Only active at night
    "end_time": "sunrise+00:30",   # Crosses midnight correctly
    # Region of Interest (x, y, width, height)
    # Example: (100, 100, 300, 200) to ignore trees at edges.
    # Set to None for full frame.
    "roi": (110, 120, 500, 220)  
}
```

## MQTT Topic Routing

The mqtt_router.cpp file takes in topics, filters them, and puts out topics as configured. 
The configuration file is a simple .ini file, and the format is fully described at the start of the .cpp file.
For example: 
```ini
# Global MQTT broker settings
[doorbell]
in_topic = camera/FrontDoor/person
cooldown = 5
out      = alert/DoorBell

[radiation]
in_topic     = sensors/radiation/cpm
op           = outside_range
min          = 1
max          = 70
#edge_trigger = true
cooldown     = 600
out          = alert/alert
out          = alert/TTS | "radiation"
```

## Audio Alerts

Instead of sending alerts to a cell phone (which may not be charged, on, or with all the people in the house, 
alerts go to an audio device made from a small BLE speaker and an ESP32 WROOM. It provides sounds related to the
alerts. For example: A person at the front door plays a doorbell (see the MQTT Topic Router above). 
A few sound effects are supported, including a cricket which plays randomly as an indicator of operation and
temperature; just like real crickets. It also supports eSpeak Next Gen TTS for voice alerts. 

See [Remote Alert](https://github.com/JamesNewton/remote-alert)

## Other settings

In the task bar "panel", you can add a temperature monitoring "applet" but it will always show 100'C, which is a BS reading from a sensor that doesn't exist. You can uncheck the "automatic sensor location" and put `/sys/class/thermal/thermal_zone1/` in the Sensor field to get JUST the CPU, and the same but ...zone2 for the GPU. 
