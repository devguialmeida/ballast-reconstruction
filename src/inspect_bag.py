from pathlib import Path
from rosbags.highlevel import AnyReader

bag = Path("data/fpso1_auto_3.bag")


'''
Inspeção inicial do bag
'''
with AnyReader([bag]) as reader:
    print(f"Duração: {(reader.end_time - reader.start_time) / 1e9:.1f} s\n")
    print(f"{'tópico':45} {'tipo':35} {'msgs':>7} {'Hz':>7}")
    dur = (reader.end_time - reader.start_time) / 1e9
    for c in sorted(reader.connections, key=lambda c: c.topic):
        hz = c.msgcount / dur if dur > 0 else 0
        print(f"{c.topic:45} {c.msgtype:35} {c.msgcount:7d} {hz:7.1f}")
        
    conns = [c for c in reader.connections if c.topic == "/tf_static"]
    for conn, t, raw in reader.messages(connections=conns):
        msg = reader.deserialize(raw, conn.msgtype)
        for tr in msg.transforms:
            tt = tr.transform.translation
            print(tr.header.frame_id, "->", tr.child_frame_id,
                  f"({tt.x:.3f}, {tt.y:.3f}, {tt.z:.3f})")

    # 2) intervalo de tempo de LiDAR e de odometria
    for topic in ["/os_cloud_node/points", "/msf_core/odometry"]:
        cs = [c for c in reader.connections if c.topic == topic]
        ts = [t for _, t, _ in reader.messages(connections=cs)]
        print(topic, "de", ts[0] / 1e9, "a", ts[-1] / 1e9)