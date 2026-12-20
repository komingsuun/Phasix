# Phasix
Phasix is A Python Base Camera Filter Using Yolo Segmentation. Linux Only!

There is unseen by most, a shadow you can live under! 

## Getting Started

```
git clone https://github.com/USERNAME/Phasix.git
```
## Instalation

It works only under linux operating system, this is because Phasix by default uses /dev/video10 as input & /dev/video11 as output devices. 
 
### Virtual Environment

```
cd Phasix
python3 -m venv .venv
Source .venv/bin/activate
```
### Dependencies
This will take several minutes so be patient

#### Install Python dependencies
```
pip install -r requirements.txt
```

#### ffmpeg
```
sudo apt update
sudo apt install ffmpeg

# check the version after finished
ffmpeg -version
```

#### opencv
```
For better result please install opencv with gpu support, you can download the source & build it on 
https://github.com/opencv/opencv
```

#### v4l2loopback
```
sudo apt update
sudo apt install v4l2loopback-dkms
```

#### Downloading Yolo Segmentation Models

During first execution application will doing self check if the segmentation model exists, no user action required.  

#### How It Works

Phasix uses YOLO instance segmentation and OpenCV to make human subjects appear transparent in a live camera feed.

##### Processing Flow

1. **Camera Input** – Captures live video frames from the camera.
2. **YOLO Segmentation** – Detects and generates segmentation masks for human subjects.
3. **Mask Processing** – Processes the segmentation masks to produce smoother and more natural edges.
4. **Transparency Effect** – Applies the transparency effect to the detected human subjects.
5. **Logo Overlay** – Optionally adds a semi-transparent Phasix logo to the video.
6. **Video Output** – Sends the processed frames to the output stream.
7. **Screenshot** - Sends echo command to application to renew the background: echo s > /tmp/yolo_control

##### Technology

- Python
- OpenCV (with CUDA is recommended)
- PyTorch
- YOLO (Ultralytics)
- FFmpeg
- v4l2loopback
  
## Running the App
```
# clean for safety
sudo modprobe -r v4l2loopback
# run the module, this configuration needed by application
sudo modprobe v4l2loopback nr_devices=2 exclusive_caps=1,1,1 video_nr=10,11,12 card_label=v4l2cam10,v4l2cam11
# run ffmpeg soon after v4l2loopback active
ffmpeg -f v4l2 -input_format mjpeg -framerate 30 -video_size 1280x720  -i /dev/video0  -vf "format=yuyv422"  -f v4l2 -r 30 /dev/video10
```
By running modprobe above you will get 2 video devices _**/dev/video10**_, _**/dev/video11**_ , you can check all devices by hit this command:  _v4l2-ctl --list-devices_
* ffmpeg streaming directly from /dev/video0 or physical device camera to /dev/video10
* Phasix will use streamed video on /dev/video10
* yolo26n-seg.pt uses /dev/video10 as input frames
* opencv stream frames by frame from yolo26n-seg.pt processed frame to /dev/video11
* External application (zoom, meet, team) use /dev/video11 as camera device you can select to

## Ready
Before your application working it needs a fresh background image from selected camera, to do that Phasix supports capturing screenshots directly from the live camera feed while running in the background.

To capture the current camera frame, execute:

```bash
echo s > /tmp/yolo_control
```

This sends a screenshot command to the running Phasix process. The application captures the current camera frame and saves it as an image, this image will used internally as background your camera. **Remember when your background changed you should do screenshot immediately!** 

## Application Screenshot

<img width="1916" height="984" alt="Selection_1480" src="https://github.com/user-attachments/assets/fce88a91-af98-4c11-9896-9689dfa5995f" />


<img width="1907" height="878" alt="Selection_1485" src="https://github.com/user-attachments/assets/136bf9ae-21c8-4edb-8014-930763a71ac3" />


# License
This project is licensed under the MIT License.

Phasix uses third-party software, including ffmpeg, which is distributed under its own respective license.

Please refer to the respective projects for their licensing terms. 

See the respective projects for their licensing terms.

**Happy Phasixing**
