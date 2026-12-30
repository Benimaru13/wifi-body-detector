/*
 * Chibueze Benneth
 CSI COLLECTION CODE
*/
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"

#include "nvs_flash.h"

#include "esp_mac.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"

#include "lwip/inet.h"
#include "lwip/netdb.h"
#include "lwip/sockets.h"
#include "ping/ping_sock.h"


#include "secrets.h"
#include "wifi_connect.h"

#include "esp_csi_gain_ctrl.h"

#define CSI_GAIN_BASELINE_PACKETS 100
#define CONFIG_SEND_FREQUENCY 100

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

static const char *TAG = "csi_recv_router";

static struct sockaddr_in dest_addr;
static int sock = -1;


static void udp_init(void) {
    int addr_family = 0;
    int ip_protocol = 0;

    dest_addr.sin_addr.s_addr = inet_addr(MAC_IP);
    dest_addr.sin_family = AF_INET;
    dest_addr.sin_port = htons(UDP_PORT);
    addr_family = AF_INET;
    ip_protocol = IPPROTO_IP;

    sock = socket(addr_family, SOCK_DGRAM, ip_protocol);
    if (sock < 0) {
        ESP_LOGE(TAG, "Unable to create socket: errno %d", errno);
    }

    // Set timeout
    struct timeval timeout;
    timeout.tv_sec = 10;
    timeout.tv_usec = 0;
    setsockopt (sock, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);

    ESP_LOGI(TAG, "Socket created, sending to %s:%d", MAC_IP, UDP_PORT);

}

static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) {
        ESP_LOGW(TAG, "<%s> wifi_csi_cb", esp_err_to_name(ESP_ERR_INVALID_ARG));
        return;
    }

    if (memcmp(info->mac, ctx, 6)) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl; // pointer pointing to the reference of wifi_csi_info_t, which is a structure 
                                                        // containing info about the csi data
    static int s_count = 0;
    static unsigned gain_baseline_packets = 0;
    static bool gain_locked = false;
    float compensate_gain = 1.0f;

    uint8_t agc_gain;
    int8_t fft_gain;
    esp_csi_gain_ctrl_get_rx_gain(rx_ctrl, &agc_gain, &fft_gain);

    if (!gain_locked) {
        // Collect the baseline before movement so the forced gain is stable.
        if (gain_baseline_packets < CSI_GAIN_BASELINE_PACKETS) {
            esp_err_t err =
                esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
            if (err == ESP_OK) {
                gain_baseline_packets++;
            } else {
                ESP_LOGE(TAG, "Failed to record RX gain: %s",
                         esp_err_to_name(err));
            }
        }

        if (gain_baseline_packets == CSI_GAIN_BASELINE_PACKETS) {
            uint8_t base_agc;
            int8_t base_fft;
            esp_err_t err = esp_csi_gain_ctrl_get_rx_gain_baseline(
                &base_agc, &base_fft);

            if (err != ESP_OK) {
                ESP_LOGE(TAG, "Failed to get RX gain baseline: %s",
                         esp_err_to_name(err));
            } else if (base_agc == 0 && base_fft == 0) {
                ESP_LOGE(TAG, "Cannot force RX gain: (0, 0) disables force gain");
            } else {
                // Force gain to the base values
                err = esp_csi_gain_ctrl_set_rx_force_gain(base_agc, base_fft);
                if (err != ESP_OK) {
                    ESP_LOGE(TAG, "Failed to force RX gain: %s",
                             esp_err_to_name(err));
                } else {
                    gain_locked = true;
                    ESP_LOGI(TAG, "RX gain locked: AGC=%u FFT=%d",
                             base_agc, base_fft);
                }
            }
        }
    }

    if (gain_locked) {
        esp_err_t err = esp_csi_gain_ctrl_get_gain_compensation(
            &compensate_gain, agc_gain, fft_gain);
        if (err != ESP_OK) {
            // Keep the existing CSI/UDP stream alive if compensation fails.
            ESP_LOGE(TAG, "Failed to calculate RX gain compensation: %s",
                     esp_err_to_name(err));
            compensate_gain = 1.0f;
        }
    }
    
    char packet_buf[1024];
    int offset = 0;

    if (!s_count) {
        ESP_LOGI(TAG, "================ CSI RECV ================");
        offset += snprintf(packet_buf + offset, sizeof(packet_buf) - offset, "mac_time, local_timestamp, num of csi values (2 * num of Subcarriers), size of Packets, first_word_invalid, data \n");
    }
    offset += snprintf(packet_buf + offset, sizeof(packet_buf) - offset, "%.6lf %d %d %d [", 
                                                                            (double)(rx_ctrl->timestamp ) / 1e6 , info->len, rx_ctrl->sig_len, info->first_word_invalid);
    
    int first_idx = !(info->first_word_invalid) ? 1 : 4;   

    if (!(info->first_word_invalid)) // add the buffer data to the array: 
        offset += snprintf(packet_buf + offset, sizeof(packet_buf) - offset, "%d", (int16_t)(compensate_gain * info->buf[0]));  
    
    for (int i = first_idx; i < info->len; i++) { // add the csi data to the array
        offset += snprintf(packet_buf + offset, sizeof(packet_buf) - offset, ",%d", (int16_t)(compensate_gain * info->buf[i]));        
    }
        
    offset += snprintf(packet_buf + offset, sizeof(packet_buf) - offset, "]\n");             
    
    s_count++;

    if (sock >= 0)
        sendto(sock, packet_buf, offset, 0, (struct sockaddr *)&dest_addr, sizeof(dest_addr));
}


static void wifi_csi_init()
{
    /**
     * @brief In order to ensure the compatibility of routers, only LLTF sub-carriers are selected.
     */

    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = false,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = true,
        .channel_filter_en = true,
        .manu_scale        = true,
        .shift             = true,
    };

    static wifi_ap_record_t s_ap_info = {0};
    ESP_ERROR_CHECK(esp_wifi_sta_get_ap_info(&s_ap_info));
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, s_ap_info.bssid));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

static esp_err_t wifi_ping_router_start()
{
    static esp_ping_handle_t ping_handle = NULL;

    esp_ping_config_t ping_config = ESP_PING_DEFAULT_CONFIG();
    ping_config.count             = 0;
    ping_config.interval_ms       = 1000 / CONFIG_SEND_FREQUENCY; // ping every 10 ms
    ping_config.task_stack_size   = 3072;
    ping_config.data_size         = 1;

    esp_netif_ip_info_t local_ip;
    esp_netif_get_ip_info(esp_netif_get_handle_from_ifkey("WIFI_STA_DEF"), &local_ip);
    ESP_LOGI(TAG, "got ip:" IPSTR ", gw: " IPSTR, IP2STR(&local_ip.ip), IP2STR(&local_ip.gw));
    ping_config.target_addr.u_addr.ip4.addr = ip4_addr_get_u32(&local_ip.gw);
    ping_config.target_addr.type = ESP_IPADDR_TYPE_V4;

    esp_ping_callbacks_t cbs = { 0 };
    esp_ping_new_session(&ping_config, &cbs, &ping_handle);
    esp_ping_start(ping_handle);

    return ESP_OK;
}


void app_main()
{   
    // initialize and flash the non volatile storage on the esp32-s3
    ESP_ERROR_CHECK(nvs_flash_init());

    // connect to wifi
    wifi_init_sta();

     // initalize udp connection
    udp_init();

    // start polling for csi
    wifi_csi_init();
    wifi_ping_router_start();

}
