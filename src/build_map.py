from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R, Slerp
from rosbags.highlevel import AnyReader

BAG = Path("data/fpso1_auto_3.bag")
JANELA = (40.0, 60.0)   # segundos depois do primeiro scan do LiDAR
VOXEL = 0.02            # 2 cm: junta pontos muito próximos
OUT = Path("out")
OUT.mkdir(exist_ok=True)

DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}

def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

def matriz_4x4(rotacao_xyzw, translacao_xyz):
    """Monta uma matriz 4x4 (rotação + posição) a partir de quaternion e vetor."""
    T = np.eye(4)
    T[:3, :3] = R.from_quat(rotacao_xyzw).as_matrix()
    T[:3, 3] = translacao_xyz
    return T

with AnyReader([BAG]) as reader:

    # --- 1) Onde o LiDAR está montado em relação ao drone (/tf_static) ---
    T_imu_os = None
    cs = [c for c in reader.connections if c.topic == "/tf_static"]
    for conn, t, raw in reader.messages(connections=cs):
        msg = reader.deserialize(raw, conn.msgtype)
        for tr in msg.transforms:
            if tr.header.frame_id == "imu_frame" and tr.child_frame_id == "os_sensor":
                q, p = tr.transform.rotation, tr.transform.translation
                T_imu_os = matriz_4x4([q.x, q.y, q.z, q.w], [p.x, p.y, p.z])
    assert T_imu_os is not None, "transformação imu_frame -> os_sensor não encontrada"
    print("T_imu_os (LiDAR no referencial do drone):\n", np.round(T_imu_os, 4))

    # --- 2) Posição do drone ao longo do tempo (odometria) ---
    cs = [c for c in reader.connections if c.topic == "/msf_core/odometry"]
    ts, pos, quat = [], [], []
    for conn, t, raw in reader.messages(connections=cs):
        m = reader.deserialize(raw, conn.msgtype)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        ts.append(stamp(m))
        pos.append([p.x, p.y, p.z])
        quat.append([q.x, q.y, q.z, q.w])
    ts, pos, quat = np.array(ts), np.array(pos), np.array(quat)
    ts, idx = np.unique(ts, return_index=True)   # slerp exige tempos estritamente crescentes
    pos, quat = pos[idx], quat[idx]
    slerp = Slerp(ts, R.from_quat(quat))

    def T_mundo_imu(t):
        """Pose do drone no instante t (posição em linha reta, rotação por slerp)."""
        T = np.eye(4)
        T[:3, :3] = slerp([t]).as_matrix()[0]
        T[:3, 3] = [np.interp(t, ts, pos[:, i]) for i in range(3)]
        return T

    # --- 3) Percorrer os scans do LiDAR dentro da janela ---
    cs = [c for c in reader.connections if c.topic == "/os_cloud_node/points"]
    pedacos, t0, n_scans = [], None, 0
    for conn, t, raw in reader.messages(connections=cs):
        cloud = reader.deserialize(raw, conn.msgtype)
        s = stamp(cloud)
        if t0 is None:
            t0 = s
        rel = s - t0
        if rel < JANELA[0]:
            continue
        if rel > JANELA[1]:
            break
        if not (ts[0] <= s <= ts[-1]):
            continue   # sem pose para este instante

        dtype = np.dtype({"names": [f.name for f in cloud.fields],
                          "formats": [DT[f.datatype] for f in cloud.fields],
                          "offsets": [f.offset for f in cloud.fields],
                          "itemsize": cloud.point_step})
        pts = np.frombuffer(cloud.data.tobytes(), dtype=dtype)
        pts = pts[pts["range"] > 0]                      # tira retornos inválidos
        xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float64)

        # cadeia: ponto no LiDAR -> referencial do drone -> mundo
        T = T_mundo_imu(s) @ T_imu_os
        xyz_mundo = xyz @ T[:3, :3].T + T[:3, 3]

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_mundo))
        pcd = pcd.voxel_down_sample(VOXEL)
        pedacos.append(np.asarray(pcd.points))
        n_scans += 1

# --- 4) Juntar, limpar e salvar ---
mapa = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(pedacos)))
mapa = mapa.voxel_down_sample(VOXEL)
mapa, _ = mapa.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
o3d.io.write_point_cloud(str(OUT / "mapa_40_60s.ply"), mapa)

box = mapa.get_axis_aligned_bounding_box()
print(f"\nscans usados: {n_scans} | pontos no mapa: {len(mapa.points)}")
print("tamanho da caixa (x, y, z) em metros:", np.round(box.get_extent(), 2))

# --- 5) Espessura da maior superfície plana (teste de qualidade) ---
modelo, inliers = mapa.segment_plane(distance_threshold=0.03, ransac_n=3, num_iterations=2000)
a, b, c, d = modelo
xyz = np.asarray(mapa.points)
dist = (xyz @ np.array([a, b, c]) + d) / np.linalg.norm([a, b, c])
perto = dist[np.abs(dist) < 0.15]
print(f"maior plano: {len(inliers)} pontos | espessura (desvio padrão): {perto.std() * 100:.1f} cm")

# Para ver a nuvem (precisa de tela):
o3d.visualization.draw_geometries([mapa])