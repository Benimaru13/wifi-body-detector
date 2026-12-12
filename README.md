# Body Pose Detector using Wifi

This project is an experimental attempt to get familiar with Wifi Signals, digital signal processing, and esp32s using a project that combines wifi routers, and micro controllers to apply wifi towards seein through walls.

Wifi is a type of E.M waves with frequencies between 2.4 and 6 GHz. Because their wavelength is so long, they usually propagate through walls unfazed. This means that they can be exploited for technology that can "see through walls"

This is what I intend to do with this project: To develop a project that can allow me to see through walls using Wifi signals from my own router

The steps I intend to take are as follows:

Things to do in order:

1. Set up Repo and Hardware (I ordered for the ESP32-S3 and it will arrive as of December 20)
2. Flash Firmware to capture & Parse Raw CSI
3. Clean and Parse the signal (Python) - this is necessary so the data is not noisy and so the neural network can latch unto real features
4. Record synchronized video (instead of manually labelling thousands of radio frames) and sync the timestamps wiht the CSI data. Use the Mediapipe pose model to extract the skeleton framework of body poses for every frame. Then pair each skeleton keypoint frame with he CSI input and train a neural net in pythorch on it till it can predict the skileotn from the wifi waves alone.