"""Load each exported map in the native Nav2 map_server and check that /map equals our grid exactly.

Run with the system ROS 2 Python (not the venv), after `source /opt/ros/jazzy/setup.bash`:
  python3 sim/scenes/check_nav2_map.py maps/s1_twin_wings_*.yaml
"""

import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim.scenes.export_map import load_map  # noqa: E402


def check(yaml_path: str, node, idx: int) -> bool:
    name = f"ssol_map_server_{idx}"
    topic = f"/{name}/map"
    proc = subprocess.Popen(["/opt/ros/jazzy/lib/nav2_map_server/map_server", "--ros-args", "-r", f"__node:={name}",
                             "-r", f"map:={topic}", "-p", f"yaml_filename:={Path(yaml_path).resolve()}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2.5)
        for tr in ("configure", "activate"):
            subprocess.run(["ros2", "lifecycle", "set", f"/{name}", tr], check=True, capture_output=True)
        got = []
        sub = node.create_subscription(OccupancyGrid, topic, got.append,
                                       QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        t0 = time.time()
        while not got and time.time() - t0 < 10:
            rclpy.spin_once(node, timeout_sec=0.5)
        node.destroy_subscription(sub)
        if not got:
            print(f"[NAV2MAP] {yaml_path}: FAIL (no /map)")
            return False
        m = got[0]
        a = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        g, origin, res = load_map(yaml_path)
        ok = (np.array_equal(a, g) and abs(m.info.resolution - res) < 1e-6
              and abs(m.info.origin.position.x - origin[0]) < 1e-6 and abs(m.info.origin.position.y - origin[1]) < 1e-6)
        print(f"[NAV2MAP] {yaml_path}: {'PASS' if ok else 'FAIL'} shape={a.shape} "
              f"cells(-1/0/100)={[(a == v).sum() for v in (-1, 0, 100)]} diff={(a != g).sum()}")
        return ok
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    rclpy.init()
    node = rclpy.create_node("ssol_map_check")
    results = [check(p, node, i) for i, p in enumerate(sys.argv[1:])]
    node.destroy_node()
    rclpy.shutdown()
    print(f"[NAV2MAP] ALL_PASS={all(results)} ({sum(results)}/{len(results)})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
