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

#### Install ffmpeg
```
sudo apt update
sudo apt install ffmpeg

# check the version after finished
ffmpeg -version
```

#### Install v4l2loopback
```
sudo apt update
sudo apt install v4l2loopback-dkms
```

#### Downloading Yolo Segmentation Models

During first execution application will doing self check if the segmentation model exists, no user action required.  

## How Phasix Works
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

## Screenshot

<img width="1916" height="984" alt="Selection_1480" src="https://github.com/user-attachments/assets/fce88a91-af98-4c11-9896-9689dfa5995f" />


<img width="1907" height="878" alt="Selection_1485" src="https://github.com/user-attachments/assets/136bf9ae-21c8-4edb-8014-930763a71ac3" />


# License
This project is licensed under the MIT License.

Phasix uses third-party software, including ffmpeg, which is distributed under its own respective license.

Please refer to the respective projects for their licensing terms. 

See the respective projects for their licensing terms.

**Happy Phasixing**
