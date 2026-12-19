import CoreWLAN
import time 

def getWifiConnection():
    client = CoreWLAN.CWWiFiClient.sharedWiFiClient()
    interface = client.interface()

    # ensure that the interface in question exists
    if not interface:
        return None

    # check if the Rssi is being "heard"
    rssi_value = interface.rssiValue()
    if not rssi_value:
        return "Rssi value is zero"

    else: 
        # obtain the RSSI information
        return {
            "Rssi Value" : rssi_value,
            "SSid value" : interface.ssid(),
            "Noise level" : interface.noiseMeasurement(),
            "Channel" : interface.channel(),
            "transmitRate" : interface.transmitRate()
            }


try: 
    while True:
        wifi_info = getWifiConnection() # call the function within the loop so that it fetches new values each time.
        print("Rssi Value", wifi_info["Rssi Value"], "db") # the higher the better (the received signal strength)
        print("SSid Value", wifi_info["SSid value"]) # name of wifi
        print("Channel", wifi_info["Channel"]) # the channel my wifi is on. kinda like the traffic route
        print("Transmission rate", wifi_info["transmitRate"], "Mbps") # maximum MBps that my computer can communicate at
        print("Noise Level", wifi_info["Noise level"], "db") # the lower the better (further from 0)
        print("Signal to Noise Ratio (SNR): ", wifi_info["Rssi Value"] - wifi_info["Noise level"])
        print("\n")
        time.sleep(1)

except KeyboardInterrupt:
        print ("Program interrupted")
        
"""
Couple key takeaways:
first the keyboardInterrupt attribute needs to be OUTSIDE teh loop to be effective
second, I cannot seem to be able to see the rssi_methods file updating live. wierd. will try to fix.
"""

