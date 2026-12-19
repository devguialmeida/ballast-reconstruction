from pathlib import Path
from rosbags.highlevel import AnyReader

bag = Path("data/fpso1_auto_3.bag")

def first_msg(reader, topic):
    cs = [c for c in reader.connections if c.topic == topic]
    for conn, t, raw in reader.messages(connections=cs):
        return t, reader.deserialize(raw, conn.msgtype)

def time_range(reader, topic):
    cs = [c for c in reader.connections if c.topic == topic]
    ts = [t for _, t, _ in reader.messages(connections=cs)]
    return ts[0] / 1e9, ts[-1] / 1e9

with AnyReader([bag]) as reader:
    # 1) frames e campos da nuvem de pontos
    _, cloud = first_msg(reader, "/os_cloud_node/points")
    print("PointCloud2 frame_id:", cloud.header.frame_id)
    print("width x height:", cloud.width, "x", cloud.height,
          "| point_step:", cloud.point_step, "| is_dense:", cloud.is_dense)
    print("campos:", [(f.name, f.datatype) for f in cloud.fields])

    # 2) frames da odometria
    for topic in ["/msf_core/odometry", "/compslam/odometry"]:
        _, odom = first_msg(reader, topic)
        p = odom.pose.pose.position
        print(f"\n{topic}")
        print("  header.frame_id:", odom.header.frame_id,
              "| child_frame_id:", odom.child_frame_id)
        print(f"  primeira posição: ({p.x:.3f}, {p.y:.3f}, {p.z:.3f})")
        print("  intervalo:", time_range(reader, topic))

    print("\nLiDAR intervalo:", time_range(reader, "/os_cloud_node/points"))

    # 3) tf_static completo, com rotações (só a primeira mensagem)
    cs = [c for c in reader.connections if c.topic == "/tf_static"]
    for conn, t, raw in reader.messages(connections=cs):
        msg = reader.deserialize(raw, conn.msgtype)
        for tr in msg.transforms:
            tt, q = tr.transform.translation, tr.transform.rotation
            print(f"{tr.header.frame_id} -> {tr.child_frame_id}",
                  f"t=({tt.x:.3f},{tt.y:.3f},{tt.z:.3f})",
                  f"q=({q.x:.3f},{q.y:.3f},{q.z:.3f},{q.w:.3f})")
        break