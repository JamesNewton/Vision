import socket

def _encode_remaining_length(length):
    encoded = bytearray()
    while True:
        byte = length % 128
        length //= 128
        if length > 0:
            byte |= 0x80
        encoded.append(byte)
        if length == 0:
            break
    return encoded

def publish_mqtt_raw(topic, message="", broker_ip="127.0.0.1", port=1883, retain=False):
    client_id = b"AaeonNode"
    topic_b = topic.encode('utf-8')
    msg_b = message.encode('utf-8')

    # CONNECT packet
    conn_payload = (
        bytearray([0x00, 0x04]) + b"MQTT" +
        bytearray([0x04, 0x02, 0x00, 0x3C]) +
        len(client_id).to_bytes(2, 'big') + client_id
    )
    connect_packet = bytearray([0x10]) + _encode_remaining_length(len(conn_payload)) + conn_payload

    # PUBLISH packet (0x31 sets retain=True, 0x30 sets retain=False)
    pub_header = 0x31 if retain else 0x30
    pub_payload = len(topic_b).to_bytes(2, 'big') + topic_b + msg_b
    publish_packet = bytearray([pub_header]) + _encode_remaining_length(len(pub_payload)) + pub_payload

    disconnect_packet = bytearray([0xE0, 0x00])

    s = None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2.0) # Prevent the script from hanging if the broker is down
        s.connect((broker_ip, port))
        
        s.sendall(connect_packet)
        connack = s.recv(4)  # Wait for CONNACK (0x20 0x02 0x00 0x00)
        if len(connack) < 4 or connack[0] != 0x20 or connack[3] != 0x00:
            raise ConnectionError(f"Broker rejected connection: {connack}")

        s.sendall(publish_packet)
        s.sendall(disconnect_packet)
    except Exception as e:
        print(f"MQTT Publish Error ({topic}): {e}")
    finally:
        if s:
            s.close()
