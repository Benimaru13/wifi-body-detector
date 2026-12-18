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
            "Transmit rate" : interface.transmitRate()
            }


wifi_info = getWifiConnection()
while True:
    print("Rssi Value", wifi_info["Rssi Value"], "db")
    print("SSid Value", wifi_info["SSid value"])
    print("Channel", wifi_info["Channel"])
    print("transmitRate", wifi_info["transmitRate"])
    print("Noise Level", wifi_info["Noise level"], "db")

    time.sleep(1)


