#!/usr/bin/env python3
"""
Node ROS 2: DecentralizedAgentNode
Class pengendali terdesentralisasi (Decentralized Multi-Agent) untuk setiap robot:
- Menerima parameter ROS 2:
    - 'agent_id' (integer 0 s.d. total_agents - 1, default: 0)
    - 'total_agents' (integer, default: 5)
    - 'use_sim_time' (boolean, default: True)
- Memetakan ID 0..4 ke topik robot:
    - Topik Kecepatan: /agent_{id+1}/cmd_vel
    - Topik Odometri:  /agent_{id+1}/odom
    - Topik Sensor LiDAR: /x1_robot_{id+1}/scan (dan /agent_{id+1}/scan)
    - Topik UWB Ranging: /agent_{id+1}/uwb/links_json, /agent_{id+1}/uwb/range_to_agent_*
    - Topik Komunikasi Status Agen: /agent_{id+1}/status
- Memiliki modular control loop terdesentralisasi (obstacle avoidance, inter-agent coordination).
"""

import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from geometry_msgs.msg import Twist, PointStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import String

from Simulasi_1.front_end_transformation_node import front_end_transformation
from Simulasi_1.bicycle_kinematic_inversion_node import bicycle_kinematic_inversion
from Simulasi_1.idapbc_actor import IDAPBC_Actor


def extract_yaw_from_quaternion(q) -> float:
    """
    Mengubah orientasi Quaternion (x, y, z, w) dari topik /odom menjadi 1 sudut biasa (theta / yaw) dalam radian.
    Mendukung objek Quaternion ROS (dengan field x, y, z, w) maupun tuple/list.
    """
    if hasattr(q, 'x'):
        x, y, z, w = q.x, q.y, q.z, q.w
    else:
        x, y, z, w = q[0], q[1], q[2], q[3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class DecentralizedAgentNode(Node):
    """
    Class Node Pengendali Terdesentralisasi untuk Satu Agen Robot dalam Kawanan (Swarm).
    Didesain untuk dieksekusi secara instan berulang kali dengan parameter agent_id berbeda.
    """

    def __init__(self):
        super().__init__('decentralized_agent_node')

        # 1. Deklarasi Parameter ROS 2
        self.declare_parameter('agent_id', 0)
        self.declare_parameter('total_agents', 5)
        self.declare_parameter('control_rate_hz', 50.0)    # Detak Jantung: Timer 50 Hz (0.02 detik)
        self.declare_parameter('safe_distance', 0.8)       # Batas aman halangan (meter)
        self.declare_parameter('max_linear_speed', 1.0)     # Kecepatan linear maks (m/s)
        self.declare_parameter('max_angular_speed', 1.5)    # Kecepatan putar maks (rad/s)
        self.declare_parameter('use_virtual_spring', True)  # Otomatis True sebagai penggerak saat use_ai=False
        self.declare_parameter('use_ai', True)              # Switch AI Otak Fisika IDAPBC_Actor (Fase 4)
        self.declare_parameter('target_distance', 2.0)      # Target jarak antar-titik depan (meter)
        self.declare_parameter('spring_k', 0.5)             # Konstanta pegas virtual
        self.declare_parameter('wheelbase', 0.5)            # Jarak antar-poros L (meter)
        self.declare_parameter('max_steer_rad', 0.523)      # Batas sudut setir (+-30 derajat)
        self.declare_parameter('model_weights_path', 'src/Simulasi-1/checkpoints/best_actor.pth') # Bobot model hasil training SAC
        self.declare_parameter('obs_influence_dist', 1.3)   # Jarak mulai tolak rintangan LiDAR (meter)
        self.declare_parameter('obs_repulsion_gain', 0.6)   # Gain gaya tolak rintangan APF
        self.declare_parameter('corridor_centering_gain', 0.0) # Nonaktif secara default agar formasi belah ketupat tidak menyempit
        self.declare_parameter('enable_navigation', True)   # Aktifkan navigasi waypoint rute logistik gudang
        self.declare_parameter('nav_gain', 0.45)            # Kecepatan dorong navigasi menuju waypoint (m/s)
        self.declare_parameter('waypoint_tolerance', 1.2)   # Jarak toleransi pencapaian waypoint (meter)
        self.declare_parameter('loop_waypoints', True)      # Ulangi rute logistik secara terus-menerus

        # 2. Pembacaan Parameter
        self.agent_id: int = self.get_parameter('agent_id').value
        self.total_agents: int = self.get_parameter('total_agents').value
        self.control_rate: float = self.get_parameter('control_rate_hz').value
        self.safe_distance: float = self.get_parameter('safe_distance').value
        self.max_lin_speed: float = self.get_parameter('max_linear_speed').value
        self.max_ang_speed: float = self.get_parameter('max_angular_speed').value
        self.use_virtual_spring: bool = self.get_parameter('use_virtual_spring').value
        self.use_ai: bool = self.get_parameter('use_ai').value
        self.target_dist: float = self.get_parameter('target_distance').value
        self.spring_k: float = self.get_parameter('spring_k').value
        self.wheelbase: float = self.get_parameter('wheelbase').value
        self.max_steer: float = self.get_parameter('max_steer_rad').value
        self.obs_influence_dist: float = float(self.get_parameter('obs_influence_dist').value)
        self.obs_repulsion_gain: float = float(self.get_parameter('obs_repulsion_gain').value)
        self.corridor_centering_gain: float = float(self.get_parameter('corridor_centering_gain').value)
        self.enable_navigation: bool = bool(self.get_parameter('enable_navigation').value)
        self.nav_gain: float = float(self.get_parameter('nav_gain').value)
        self.waypoint_tolerance: float = float(self.get_parameter('waypoint_tolerance').value)
        self.loop_waypoints: bool = bool(self.get_parameter('loop_waypoints').value)

        # Rute Waypoint Logistik Gudang Industri (Loading Barat <-> Conveyor Belt Timur)
        self.waypoints: List[Tuple[float, float, str]] = [
            (4.5, 2.2, "Lorong Timur-Utara (Bypass Kargo)"),
            (10.2, 0.0, "Zona Unloading (Conveyor Belt)"),
            (4.5, -2.2, "Lorong Timur-Selatan"),
            (0.0, 0.0, "Area Pusat Staging"),
            (-4.5, 2.2, "Lorong Barat-Utara (Bypass Kargo)"),
            (-10.2, 0.0, "Zona Loading Barat"),
            (-4.5, -2.2, "Lorong Barat-Selatan"),
            (0.0, 0.0, "Area Pusat Staging"),
        ]
        self.current_wp_idx: int = 0
        self.mission_completed: bool = False

        # Tabel posisi spawn awal robot di dunia Gazebo (Diamond Formation)
        # Digunakan untuk mentransformasikan odometri lokal Gazebo DiffDrive (yang selalu mulai dari 0,0)
        # menjadi koordinat global dunia yang nyata.
        self.spawn_positions: Dict[int, Tuple[float, float, float]] = {
            0: (3.0, 0.0, 0.0),    # Agent 0 (Depan / Apex)
            1: (0.0, 2.5, 0.0),    # Agent 1 (Kiri)
            2: (0.0, 0.0, 0.0),    # Agent 2 (Pusat)
            3: (0.0, -2.5, 0.0),   # Agent 3 (Kanan)
            4: (-3.0, 0.0, 0.0),   # Agent 4 (Belakang)
        }

        # Parameter spawn posisi custom jika di-override via launch file
        self.declare_parameter('spawn_x', self.spawn_positions[self.agent_id][0])
        self.declare_parameter('spawn_y', self.spawn_positions[self.agent_id][1])
        self.declare_parameter('spawn_yaw', self.spawn_positions[self.agent_id][2])
        self.spawn_x = float(self.get_parameter('spawn_x').value)
        self.spawn_y = float(self.get_parameter('spawn_y').value)
        self.spawn_yaw = float(self.get_parameter('spawn_yaw').value)
        self.spawn_positions[self.agent_id] = (self.spawn_x, self.spawn_y, self.spawn_yaw)

        # Inisialisasi Otak Fisika AI (IDAPBC_Actor) dengan dukungan otomatis GPU/CUDA & Force Scale
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy = IDAPBC_Actor(state_dim=4, force_scale=10.0).to(self.device)
        configured_path: str = str(self.get_parameter('model_weights_path').value)
        candidate_paths = [
            configured_path,
            os.path.join(os.path.expanduser('~'), 'l-team_ws', configured_path),
            os.path.join(os.path.expanduser('~'), 'l-team_ws/src/Simulasi-1/checkpoints/best_actor.pth'),
        ]
        loaded = False
        for p in candidate_paths:
            if os.path.exists(p):
                try:
                    self.policy.load_state_dict(torch.load(p, map_location=self.device))
                    self.get_logger().info(f"[Agent {self.agent_id}] Berhasil memuat bobot hasil latihan dari {p}")
                    loaded = True
                    break
                except Exception as e:
                    self.get_logger().warn(f"[Agent {self.agent_id}] Gagal memuat bobot dari {p}: {e}")
        if not loaded:
            self.get_logger().info(f"[Agent {self.agent_id}] Menggunakan bobot awal IDAPBC_Actor ({configured_path} belum ditemukan).")
        self.policy.eval()

        # Mapping penomoran topik (ID 0 -> /agent_0, ID 1 -> /agent_1, dst)
        self.prefix: str = f"/agent_{self.agent_id}"
        self.robot_name: str = f"x1_robot_{self.agent_id + 1}"

        # 3. State Internal & Posisi Sesuai Panduan:
        # Format 4 angka sederhana: [x, y, kecepatan, arah_hadap]
        self.ego_state: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.neighbor_states: Dict[int, List[float]] = {}

        # Titik Kontrol Depan "Hidung" Robot (front_end_transformation, d = 0.25 meter)
        self.front_d: float = 0.25
        self.ego_front_point: List[float] = [0.0, 0.0]
        self.neighbor_front_points: Dict[int, List[float]] = {}
        self.last_fx: float = 0.0
        self.last_fy: float = 0.0
        self.last_v: float = 0.0
        self.last_delta: float = 0.0

        self.current_x: float = 0.0
        self.current_y: float = 0.0
        self.current_yaw: float = 0.0
        self.current_lin_vel: float = 0.0
        self.current_ang_vel: float = 0.0
        self.odom_received: bool = False

        # Sensor LiDAR Data & Gaya Tolak Rintangan APF
        self.min_front_dist: float = float('inf')
        self.min_left_dist: float = float('inf')
        self.min_right_dist: float = float('inf')
        self.obs_fx_body: float = 0.0
        self.obs_fy_body: float = 0.0
        self.scan_received: bool = False

        # Sensor UWB Data: neighbor_id -> measured_distance (m)
        self.uwb_neighbors_dist: Dict[int, float] = {}
        self.uwb_received: bool = False

        # 4. Konfigurasi QoS "Live Streaming" agar Tidak Ngelag (Sesuai Panduan Swarm):
        # - BEST_EFFORT : Tidak usah mengirim ulang paket data yang hilang di jalan.
        # - KEEP_LAST dengan depth=1 : Hanya simpan 1 data paling baru di memori, buang data lama agar tidak menumpuk.
        # - VOLATILE : Tidak perlu tahu riwayat masa lalu, cukup tahu data saat ini saja.
        self.qos_realtime = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE
        )

        # QoS Perintah Motor / cmd_vel (Reliable, depth=1, Volatile)
        # depth=1 & Volatile mencegah lag antrean kecepatan, Reliable menjamin kompatibilitas driver/bridge simulator
        qos_cmd_vel = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE
        )

        # 5. Publisher
        # Kontrol kecepatan ke driver motor robot
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            f"{self.prefix}/cmd_vel",
            qos_cmd_vel
        )

        # Broadcast status lokal agen ke jaringan swarm ("Obrolan" antar-agen terdesentralisasi)
        self.status_pub = self.create_publisher(
            String,
            f"{self.prefix}/status",
            self.qos_realtime
        )

        # =====================================================================
        # 6. Pasang "Telinga" untuk Mendengar Posisi (Subscriber /odom)
        # =====================================================================

        # A. Dengar diri sendiri:
        # Robot ID 0 men-subscribe /agent_0/odom lalu menyimpannya di variabel ego_state
        self.ego_odom_sub = self.create_subscription(
            Odometry,
            f"/agent_{self.agent_id}/odom",
            self.ego_odom_callback,
            self.qos_realtime
        )

        # B. Dengar tetangga:
        # Pakai looping (for i in range(5)), jika i bukan ID dirinya sendiri,
        # maka robot akan men-subscribe /agent_i/odom dan menyimpannya di dalam dictionary neighbor_states
        self.neighbor_odom_subs = []
        for i in range(self.total_agents):
            if i != self.agent_id:
                self.neighbor_states[i] = [0.0, 0.0, 0.0, 0.0]
                sub = self.create_subscription(
                    Odometry,
                    f"/agent_{i}/odom",
                    lambda msg, neighbor_id=i: self.neighbor_odom_callback(msg, neighbor_id),
                    self.qos_realtime
                )
                self.neighbor_odom_subs.append(sub)

        # 7. Subscriber Sensor LiDAR & UWB
        # LiDAR Scan
        scan_topic = f"/{self.robot_name}/scan"
        self.scan_sub = self.create_subscription(
            LaserScan,
            scan_topic,
            self.scan_callback,
            self.qos_realtime
        )

        # UWB Data Links JSON
        self.uwb_sub = self.create_subscription(
            String,
            f"{self.prefix}/uwb/links_json",
            self.uwb_callback,
            self.qos_realtime
        )

        # 8. Loop Kontrol Terdesentralisasi (Timer Callback)
        timer_period = 1.0 / self.control_rate
        self.timer = self.create_timer(timer_period, self.control_loop)

        self.get_logger().info(
            f"=====================================================\n"
            f" [DecentralizedAgentNode AKTIF]\n"
            f"  - Agent ID       : {self.agent_id} (Robot: {self.robot_name})\n"
            f"  - Total Agents   : {self.total_agents}\n"
            f"  - Topic cmd_vel  : {self.prefix}/cmd_vel\n"
            f"  - Topic odom     : {self.prefix}/odom\n"
            f"  - Topic LiDAR    : {scan_topic}\n"
            f"  - Topic UWB      : {self.prefix}/uwb/links_json\n"
            f"  - Status Topic   : {self.prefix}/status\n"
            f"  - Control Rate   : {self.control_rate} Hz\n"
            f"====================================================="
        )

    # =========================================================================
    # Callbacks Penerimaan Sensor & Odometri
    # =========================================================================

    def ego_odom_callback(self, msg: Odometry):
        """
        Dengar diri sendiri:
        Menerima data /agent_id/odom, menghitung posisi global di Gazebo dengan menambahkan titik spawn awal,
        lalu menyimpannya di variabel self.ego_state [x, y, kecepatan, arah_hadap].
        """
        init_x, init_y, init_yaw = self.spawn_positions.get(self.agent_id, (0.0, 0.0, 0.0))
        odom_x = float(msg.pose.pose.position.x)
        odom_y = float(msg.pose.pose.position.y)
        x = float(init_x + odom_x * math.cos(init_yaw) - odom_y * math.sin(init_yaw))
        y = float(init_y + odom_x * math.sin(init_yaw) + odom_y * math.cos(init_yaw))

        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        kecepatan = float(math.sqrt(vx**2 + vy**2))
        odom_yaw = float(extract_yaw_from_quaternion(msg.pose.pose.orientation))
        arah_hadap = float(init_yaw + odom_yaw)

        # Simpan 4 angka sederhana sesuai panduan: [x, y, kecepatan, arah_hadap]
        self.ego_state = [x, y, kecepatan, arah_hadap]

        # Hitung titik depan "hidung" robot (front_end_transformation)
        # zx = x + d * cos(theta), zy = y + d * sin(theta)
        zx = float(x + self.front_d * math.cos(arah_hadap))
        zy = float(y + self.front_d * math.sin(arah_hadap))
        self.ego_front_point = [zx, zy]

        # Sinkronkan ke variabel internal
        self.current_x = x
        self.current_y = y
        self.current_lin_vel = kecepatan
        self.current_yaw = arah_hadap
        self.current_ang_vel = float(msg.twist.twist.angular.z)
        self.odom_received = True

    def neighbor_odom_callback(self, msg: Odometry, neighbor_id: int):
        """
        Dengar tetangga:
        Menerima data /agent_i/odom dari robot rekan (i != self.agent_id),
        menghitung posisi global rekan dengan menambahkan titik spawn awal rekan,
        lalu menyimpannya di dalam dictionary self.neighbor_states[neighbor_id].
        """
        init_x, init_y, init_yaw = self.spawn_positions.get(neighbor_id, (0.0, 0.0, 0.0))
        odom_x = float(msg.pose.pose.position.x)
        odom_y = float(msg.pose.pose.position.y)
        x = float(init_x + odom_x * math.cos(init_yaw) - odom_y * math.sin(init_yaw))
        y = float(init_y + odom_x * math.sin(init_yaw) + odom_y * math.cos(init_yaw))

        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        kecepatan = float(math.sqrt(vx**2 + vy**2))
        odom_yaw = float(extract_yaw_from_quaternion(msg.pose.pose.orientation))
        arah_hadap = float(init_yaw + odom_yaw)

        # Simpan ke dictionary neighbor_states dengan key neighbor_id
        self.neighbor_states[neighbor_id] = [x, y, kecepatan, arah_hadap]

        # Hitung titik depan "hidung" robot tetangga (front_end_transformation)
        zx = float(x + self.front_d * math.cos(arah_hadap))
        zy = float(y + self.front_d * math.sin(arah_hadap))
        self.neighbor_front_points[neighbor_id] = [zx, zy]

    # Alias untuk kompatibilitas
    odom_callback = ego_odom_callback

    def scan_callback(self, msg: LaserScan):
        """Menerima data LiDAR untuk deteksi rintangan omnidirectional."""
        ranges = np.array(msg.ranges)
        # Filter nilai tidak valid (inf / nan) dengan max_range
        valid_ranges = np.where(
            np.isnan(ranges) | np.isinf(ranges) | (ranges < msg.range_min),
            msg.range_max,
            ranges
        )
        total_samples = len(valid_ranges)
        if total_samples == 0:
            return

        # Hitung sudut akurat tiap sinar (Gazebo gpu_lidar memakai min_angle=-pi s/d +pi, sehingga 0 rad = DEPAN)
        inc = msg.angle_increment if msg.angle_increment != 0 else (2.0 * math.pi / total_samples)
        angles = msg.angle_min + np.arange(total_samples) * inc

        # Sektor depan (+/- 35 derajat), kiri (+35 s.d. +100 derajat), kanan (-100 s.d. -35 derajat)
        rad35 = math.radians(35.0)
        rad100 = math.radians(100.0)
        front_sector = valid_ranges[np.abs(angles) <= rad35]
        left_sector = valid_ranges[(angles > rad35) & (angles <= rad100)]
        right_sector = valid_ranges[(angles < -rad35) & (angles >= -rad100)]

        self.min_front_dist = float(np.min(front_sector)) if len(front_sector) > 0 else msg.range_max
        self.min_left_dist = float(np.min(left_sector)) if len(left_sector) > 0 else msg.range_max
        self.min_right_dist = float(np.min(right_sector)) if len(right_sector) > 0 else msg.range_max

        # =====================================================================
        # Artificial Potential Field (APF): Gaya Tolak Rintangan LiDAR
        # =====================================================================
        # Deteksi rintangan fisik (dinding, rak, pilar, palet) di dalam radius pengaruh
        obs_mask = (valid_ranges < self.obs_influence_dist) & (valid_ranges > (msg.range_min + 0.05))
        if np.any(obs_mask):
            r = valid_ranges[obs_mask]
            th = angles[obs_mask]

            # Filter titik LiDAR yang mengenai robot tetangga (agar tidak salah mengira teman sebagai dinding!)
            if self.odom_received and len(self.neighbor_states) > 0:
                hx = self.current_x + r * np.cos(self.current_yaw + th)
                hy = self.current_y + r * np.sin(self.current_yaw + th)
                is_static_obs = np.ones(len(r), dtype=bool)
                for nid, n_st in self.neighbor_states.items():
                    if nid != self.agent_id and (n_st[0] != 0.0 or n_st[1] != 0.0):
                        dist_sq = (hx - n_st[0]) ** 2 + (hy - n_st[1]) ** 2
                        is_static_obs &= (dist_sq > (0.70 ** 2))
                r = r[is_static_obs]
                th = th[is_static_obs]

            if len(r) > 0:
                # Besaran gaya tolak per-sinar: F_rep = k * (1/r - 1/d0) * (1 / r^2)
                f_mag = self.obs_repulsion_gain * (1.0 / r - 1.0 / self.obs_influence_dist) * (1.0 / (r ** 2))
                f_mag = np.clip(f_mag, 0.0, 2.5)

                # Vektor gaya tolak (mendorong robot menjauhi rintangan statis)
                fx_body = -np.sum(f_mag * np.cos(th)) / float(total_samples) * 20.0
                fy_body = -np.sum(f_mag * np.sin(th)) / float(total_samples) * 20.0

                # Batasi magnitudo gaya APF agar tetap halus
                f_norm = math.hypot(fx_body, fy_body)
                if f_norm > 1.2:
                    fx_body = (fx_body / f_norm) * 1.2
                    fy_body = (fy_body / f_norm) * 1.2

                self.obs_fx_body = float(fx_body)
                self.obs_fy_body = float(fy_body)
            else:
                self.obs_fx_body = 0.0
                self.obs_fy_body = 0.0
        else:
            self.obs_fx_body = 0.0
            self.obs_fy_body = 0.0

        self.scan_received = True

    def uwb_callback(self, msg: String):
        """Menerima jarak UWB ke agen tetangga dalam format JSON Cerdas UWB Tracker."""
        try:
            data = json.loads(msg.data)
            # data: {"links": [{"A": "1002", "R": "3.89"}, ...]}
            if "links" in data:
                for link in data["links"]:
                    anchor_id = int(link["A"])
                    # Konversi Anchor ID 1001..1005 ke Agent ID 0..4
                    neighbor_id = (anchor_id - 1001)
                    dist = float(link["R"])
                    self.uwb_neighbors_dist[neighbor_id] = dist
                self.uwb_received = True
        except Exception as e:
            self.get_logger().warn(f"Gagal mem-parsing payload UWB: {e}")

    def peer_status_callback(self, msg: String, peer_id: int):
        """Menerima pesan status dari agen rekan di jaringan terdesentralisasi."""
        try:
            self.peers_state[peer_id] = json.loads(msg.data)
        except Exception:
            pass

    # =========================================================================
    # Loop Pengendalian Terdesentralisasi (Detak Jantung 50 Hz)
    # =========================================================================

    def control_loop(self):
        """
        Detak jantung robot (Timer 50 Hz / 0.02 detik):
        Setiap 0.02 detik sekali mengecek data terbaru di ego_state dan neighbor_states,
        mencetak ke terminal untuk verifikasi kelancaran komunikasi,
        lalu mengirim perintah gerak (Twist) melalui "mulut" publisher (/agent_i/cmd_vel).
        """
        # 1. Cek data terbaru & cetak status ke terminal
        mode_str = "AI IDAPBC" if self.use_ai else ("Pegas" if self.use_virtual_spring else "Diam")
        ego_str = f"[{self.ego_state[0]:.2f}, {self.ego_state[1]:.2f}, {self.ego_state[2]:.2f}, {self.ego_state[3]:.2f}]"
        self.get_logger().info(
            f"[Agent {self.agent_id} | {mode_str} 50Hz] ego: {ego_str} | F_pH=({self.last_fx:.3f}, {self.last_fy:.3f}) -> v={self.last_v:.3f}m/s, setir={math.degrees(self.last_delta):.1f}deg",
            throttle_duration_sec=0.5
        )

        # 2. Publikasikan status lokal agen ke jaringan swarm
        self.publish_agent_status()

        # 3. Hitung perintah gerak (Decentralized Control Law)
        cmd = self.compute_control_command()

        # 4. "Mulut" Robot: Kirimkan perintah Twist ke motor differential drive Gazebo
        self.cmd_vel_pub.publish(cmd)

    def publish_agent_status(self):
        """Mempublikasikan kondisi internal agen untuk dibaca oleh agen tetangga."""
        status_dict = {
            "agent_id": self.agent_id,
            "timestamp": self.get_clock().now().to_msg().sec,
            "ego_state": [round(val, 3) for val in self.ego_state],
            "ego_front_point": [round(val, 3) for val in self.ego_front_point],
            "neighbor_states": {
                str(k): [round(val, 3) for val in v] for k, v in self.neighbor_states.items()
            },
            "neighbor_front_points": {
                str(k): [round(val, 3) for val in v] for k, v in self.neighbor_front_points.items()
            },
            "uwb_neighbors": self.uwb_neighbors_dist,
            "min_front_dist": round(self.min_front_dist, 2),
        }
        msg = String()
        msg.data = json.dumps(status_dict)
        self.status_pub.publish(msg)

    def compute_control_command(self) -> Twist:
        """
        Kalkulasi perintah kecepatan (Linear & Angular).
        Mendukung Switch self.use_ai:
        - True  : Otak Fisika AI (IDAPBC_Actor)
        - False : Rumus Pegas Virtual Sederhana (Fase 3)
        """
        cmd = Twist()

        # 1. Fitur Keamanan: Anti-Stuck & Reverse Recovery jika rintangan statis depan terlalu dekat (< 0.38 m)
        if self.scan_received and self.min_front_dist < 0.38 and abs(self.obs_fx_body) > 0.05:
            # Mundur perlahan sambil memutar kemudi menjauhi rintangan yang paling sempit
            cmd.linear.x = -0.15
            cmd.angular.z = 0.5 if self.min_left_dist > self.min_right_dist else -0.5
            self.last_v = cmd.linear.x
            self.last_delta = cmd.angular.z
            return cmd

        if not self.odom_received:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            return cmd

        total_fx = 0.0
        total_fy = 0.0

        # ---------------------------------------------------------------------
        # 1. Komponen Pegas Virtual (Virtual Spring Baseline)
        # ---------------------------------------------------------------------
        if self.use_virtual_spring:
            zx_ego, zy_ego = self.ego_front_point
            v_spring_fx = 0.0
            v_spring_fy = 0.0
            valid_nbrs = 0

            for nid, n_pt in self.neighbor_front_points.items():
                if n_pt == [0.0, 0.0]:
                    continue

                dx = n_pt[0] - zx_ego
                dy = n_pt[1] - zy_ego
                dist = math.hypot(dx, dy)

                if dist < 0.05:
                    continue

                dist_error = dist - self.target_dist
                f_mag = self.spring_k * dist_error

                v_spring_fx += f_mag * (dx / dist)
                v_spring_fy += f_mag * (dy / dist)
                valid_nbrs += 1

            if valid_nbrs > 0:
                total_fx += v_spring_fx / math.sqrt(valid_nbrs)
                total_fy += v_spring_fy / math.sqrt(valid_nbrs)

        # ---------------------------------------------------------------------
        # 2. Komponen Otak Fisika AI (IDAPBC_Actor Port-Hamiltonian)
        # ---------------------------------------------------------------------
        if self.use_ai:
            ego_front = np.array([
                self.ego_front_point[0],
                self.ego_front_point[1],
                self.current_lin_vel,
                self.current_yaw
            ], dtype=np.float32)
            t_ego = torch.FloatTensor(ego_front).unsqueeze(0) # [1, 4]

            nbr_fronts_list = []
            for nid in sorted(self.neighbor_front_points.keys()):
                if nid in self.neighbor_states and nid != self.agent_id:
                    nbr_pt = self.neighbor_front_points[nid]
                    nbr_st = self.neighbor_states[nid]
                    nbr_fronts_list.append([nbr_pt[0], nbr_pt[1], nbr_st[2], nbr_st[3]])

            if len(nbr_fronts_list) > 0:
                neighbor_fronts = np.array(nbr_fronts_list, dtype=np.float32)
                t_neighbors = torch.FloatTensor(neighbor_fronts).unsqueeze(0).to(self.device) # [1, N, 4]
            else:
                t_neighbors = torch.empty((1, 0, 4), dtype=torch.float32, device=self.device)

            F_pH = self.policy(t_ego.to(self.device), t_neighbors)[0].detach().cpu() # [1, 2]
            ai_fx = float(F_pH[0, 0].item())
            ai_fy = float(F_pH[0, 1].item())

            total_fx += ai_fx
            total_fy += ai_fy

        # 3. Komponen Gaya Tolak Rintangan LiDAR (Artificial Potential Field / APF)
        # Mentransformasikan vektor gaya tolak dari Body Frame robot ke Global Frame
        if self.scan_received and (abs(self.obs_fx_body) > 1e-4 or abs(self.obs_fy_body) > 1e-4):
            cos_yaw = math.cos(self.current_yaw)
            sin_yaw = math.sin(self.current_yaw)
            f_obs_x = self.obs_fx_body * cos_yaw - self.obs_fy_body * sin_yaw
            f_obs_y = self.obs_fx_body * sin_yaw + self.obs_fy_body * cos_yaw
            total_fx += f_obs_x
            total_fy += f_obs_y

        # 4. Soft Corridor Centering: Mencegah kawanan hanyut (drift) ke rak dinding di sumbu Y
        # Membimbing robot agar tetap berada di dalam lorong utama gudang (sekitar y=0)
        total_fy -= self.corridor_centering_gain * self.current_y

        # 5. Navigasi Waypoint Logistik (Virtual Leader / Swarm Centroid Consensus)
        if self.enable_navigation and not self.mission_completed and len(self.waypoints) > 0:
            pts_x = [self.current_x]
            pts_y = [self.current_y]
            for nid, n_st in self.neighbor_states.items():
                if nid != self.agent_id:
                    pts_x.append(n_st[0])
                    pts_y.append(n_st[1])
            cx = sum(pts_x) / len(pts_x)
            cy = sum(pts_y) / len(pts_y)

            wx, wy, wp_name = self.waypoints[self.current_wp_idx]
            dx_wp = wx - cx
            dy_wp = wy - cy
            dist_wp = math.hypot(dx_wp, dy_wp)

            if dist_wp < self.waypoint_tolerance:
                if self.current_wp_idx + 1 < len(self.waypoints):
                    self.current_wp_idx += 1
                elif self.loop_waypoints:
                    self.current_wp_idx = 0
                else:
                    self.mission_completed = True
                if self.agent_id == 0:
                    next_wp = self.waypoints[self.current_wp_idx]
                    self.get_logger().info(
                        f"[MISI LOGISTIK] '{wp_name}' tercapai! Menuju -> {next_wp[2]} ({next_wp[0]}, {next_wp[1]})"
                    )
            else:
                nav_mag = min(self.nav_gain, 0.4 * dist_wp)
                total_fx += nav_mag * (dx_wp / dist_wp)
                total_fy += nav_mag * (dy_wp / dist_wp)

        # Jika kedua mode dinonaktifkan
        if not self.use_ai and not self.use_virtual_spring:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            return cmd

        fx = total_fx
        fy = total_fy

        # Batasi besar gaya tarikan agar kecepatan tidak melebihi max_lin_speed
        f_norm = math.hypot(fx, fy)
        if f_norm > self.max_lin_speed:
            fx = (fx / f_norm) * self.max_lin_speed
            fy = (fy / f_norm) * self.max_lin_speed

        # Deadband: jika formasi sangat presisi dan gaya sangat kecil (< 0.01 m/s), hentikan robot
        if f_norm < 0.01:
            fx = 0.0
            fy = 0.0

        # Teruskan ke Invers Kinematika Sepeda: (Fx, Fy) -> (v_target, delta)
        v_target, delta, theta_dot, raw_delta = bicycle_kinematic_inversion(
            Fx=fx,
            Fy=fy,
            theta=self.current_yaw,
            d=self.front_d,
            L=self.wheelbase,
            max_steer=self.max_steer,
            eps=1e-5
        )

        # Perlambat kecepatan maju secara dinamis jika ada rintangan di depan dalam jarak 0.9 m
        if self.scan_received and self.min_front_dist < 0.9 and v_target > 0.0:
            speed_factor = max(0.15, (self.min_front_dist - 0.45) / 0.45)
            v_target = v_target * speed_factor

        self.last_fx = fx
        self.last_fy = fy
        self.last_v = v_target
        self.last_delta = delta

        cmd.linear.x = float(v_target)
        cmd.angular.z = float(delta)
        return cmd

    def stop_robot(self):
        """Mengirimkan perintah berhenti ke motor robot."""
        stop_cmd = Twist()
        self.cmd_vel_pub.publish(stop_cmd)


def main(args=None):
    rclpy.init(args=args)
    node = DecentralizedAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
