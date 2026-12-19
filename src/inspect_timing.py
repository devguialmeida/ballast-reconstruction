from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader

bag = Path("data/fpso1_auto_3.bag")
DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}

def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

with AnyReader([bag]) as reader:
    # 1) tf_static completo (todas as mensagens), com rotações
    seen = set()
    cs = [c for c in reader.connections if c.topic == "/tf_static"]
    for conn, t, raw in reader.messages(connections=cs):
        msg = reader.deserialize(raw, conn.msgtype)
        for tr in msg.transforms:
            key = (tr.header.frame_id, tr.child_frame_id)
            if key in seen:
                continue
            seen.add(key)
            tt, q = tr.transform.translation, tr.transform.rotation
            print(f"{key[0]} -> {key[1]}  t=({tt.x:.4f},{tt.y:.4f},{tt.z:.4f})"
                  f"  q(xyzw)=({q.x:.4f},{q.y:.4f},{q.z:.4f},{q.w:.4f})")

    # 2) header.stamp vs. tempo de gravação do bag
    for topic in ["/os_cloud_node/points", "/msf_core/odometry"]:
        cs = [c for c in reader.connections if c.topic == topic]
        diffs = []
        for i, (conn, t, raw) in enumerate(reader.messages(connections=cs)):
            if i >= 200:
                break
            msg = reader.deserialize(raw, conn.msgtype)
            diffs.append(t * 1e-9 - stamp(msg))
        print(f"{topic}: bag_time - header.stamp  média={np.mean(diffs):.4f} s"
              f"  min={np.min(diffs):.4f}  max={np.max(diffs):.4f}")

    # 3) campos por ponto de uma nuvem
    cs = [c for c in reader.connections if c.topic == "/os_cloud_node/points"]
    for conn, t, raw in reader.messages(connections=cs):
        cloud = reader.deserialize(raw, conn.msgtype)
        break
    dtype = np.dtype({"names": [f.name for f in cloud.fields],
                      "formats": [DT[f.datatype] for f in cloud.fields],
                      "offsets": [f.offset for f in cloud.fields],
                      "itemsize": cloud.point_step})
    pts = np.frombuffer(cloud.data.tobytes(), dtype=dtype)
    print("\nbigendian:", cloud.is_bigendian, "| pontos:", len(pts))
    print("t  (min, max):", pts["t"].min(), pts["t"].max())
    print("range == 0:", int((pts["range"] == 0).sum()),
          "| x==y==z==0:", int(((pts["x"] == 0) & (pts["y"] == 0) & (pts["z"] == 0)).sum()))
    print("x, y, z min:", pts["x"].min(), pts["y"].min(), pts["z"].min())
    print("x, y, z max:", pts["x"].max(), pts["y"].max(), pts["z"].max())

    # 4) trajetória resumida (uma linha a cada ~10 s) a partir do início do LiDAR
    t0 = 1675975620.829277
    cs = [c for c in reader.connections if c.topic == "/msf_core/odometry"]
    last_print, dist, prev = -99, 0.0, None
    for conn, t, raw in reader.messages(connections=cs):
        m = reader.deserialize(raw, conn.msgtype)
        s, p = stamp(m), m.pose.pose.position
        xyz = np.array([p.x, p.y, p.z])
        if prev is not None:
            dist += np.linalg.norm(xyz - prev)
        prev = xyz
        if s - last_print >= 10:
            print(f"t={s - t0:7.1f} s  pos=({p.x:6.2f},{p.y:6.2f},{p.z:6.2f})  dist={dist:6.1f} m")
            last_print = s