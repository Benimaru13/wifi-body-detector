

# Wifi Body Pose Detector
> 🚧 **Status: Active Development (Pre-Alpha)** — Currently building the first barebones vertical stack (a basic pipeline involving extracting CSI info, filtering and trnasforming it into freqneucy information and using it to train a 1-D neural network to understand how the changes in these frequencies map to certain body poses.)

This project is an interface that allows users to see through walls and read body poses using only wifi signals. I am developing it because I want to understand how digital signal processing best, and how wifi signals can be applied to support computer vision applications, such as detecting falls in another room or reading gestures in another room.

## Current Features
* [x] Basic Filtering pipeline (Hampel Filter and Butterworth filter to remove outliers and isolate for only the relevant frequency bands)
* [x] Fast Fourier Transform pipeline (To convert the time domain of the waveform into a frequency domain and seperate the distinct frequencies that compose the waveform)
* [ ] Implement, process, and sanitize CSI information *(In Progress)*
* [ ] Implement a barebones Pytorch Pose Regressor to be trained on the wifi pipeline and to output keypoints overlaid on the camera feed.  *(Planned)*
* [ ] Synchronized recording *(Planned)*

## Getting Started (Current Build)
run this command:
git clone https://github.com/Benimaru13/wifi-body-detector.git main

in your terminal to clone the repo

then run 
pip install -r requirements.txt

to install the dependencies

## Architecture / Tech Stack
I am only using Python to develop this so you only need to have python installed on your computer. 
To be able to do this experiment yourself, you would need a way to collect Wifi CSI data, so you can use an ESP32-S3 microcontroller to do so (if you want to follow along).
Finally. you would also need a Transmitter and Receiver of the wifi signal, so if you are at home with a router, your router can serve as a Transmitter and your laptop / computer can serve as a receiver.

## To Do
properly calibrate Wifi CSI data by collecting data of:
- a still, quiet room
- a still room with the target action being performend

Reference:
https://ruview.blog/wifi-csi-calibration/
