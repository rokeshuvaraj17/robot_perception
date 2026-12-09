#!/usr/bin/env python3
"""Developer-only ROS-interface smoke test using local stubs, not actual ROS.

Verifies capture services, /scan callback, Image publishing, CSV and LIVE stream
without needing Jazzy. The real robot remains the final acceptance test.
"""
import sys
import types
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def register(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class Msg:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class Logger:
    def info(self, msg): pass
    def warn(self, msg): pass
    def error(self, msg): raise AssertionError(msg)


class Node:
    def __init__(self, name):
        self.name = name
        self.publishers = {}
        self.services = {}

    def declare_parameter(self, name, default):
        if name == 'save_folder':
            default = str(OUTPUT)
        return Msg(value=default)

    def create_subscription(self, *args): return None
    def create_timer(self, *args): return None
    def create_publisher(self, cls, topic, queue):
        pub = Publisher()
        self.publishers[topic] = pub
        return pub

    def create_service(self, cls, topic, callback):
        self.services[topic] = callback

    def get_logger(self): return Logger()
    def destroy_node(self): return True


class Bridge:
    def cv2_to_imgmsg(self, frame, encoding):
        assert encoding == 'bgr8'
        assert frame.shape == (1015,1120,3)
        return Msg(frame=frame, header=None)


OUTPUT = Path(tempfile.mkdtemp(prefix='ssol_ros_mock_'))
register('rclpy', init=lambda **kw: None, ok=lambda: False, shutdown=lambda: None, spin=lambda n: None)
register('rclpy.node', Node=Node)
register('rclpy.qos', QoSProfile=lambda **kw: None, ReliabilityPolicy=Msg(BEST_EFFORT=1),
         HistoryPolicy=Msg(KEEP_LAST=1))
register('cv_bridge', CvBridge=Bridge)
register('sensor_msgs'); register('sensor_msgs.msg', Image=Msg, LaserScan=Msg)
register('std_msgs'); register('std_msgs.msg', String=Msg, Float32MultiArray=Msg)
register('std_srvs'); register('std_srvs.srv', Trigger=Msg)

from ssol_mbot_demo.demo_node import SsolDemo

node = SsolDemo()
resp = lambda: Msg(success=False, message='')

def call(service):
    result = node.services['/ssol_demo/' + service](None, resp())
    assert result.success, result.message


def send(which):
    r = np.full(360, 4.)
    # 360 angles and sample bearings: indices near PI=180, for +/-4..24deg.
    r[180:210] = 3.5 if which == 'A' else 3.2
    msg = Msg(ranges=r, angle_min=-np.pi, angle_increment=2*np.pi/360,
              range_min=.15, range_max=12.0, header=Msg())
    node.last_processed = 0.0  # Pretend a full frame elapsed in this stub.
    node.on_scan(msg)

send('A')
call('capture_a')
for i in range(8): send('A')
assert node.experiment.ref_ready == [True, False]
call('capture_b')
for i in range(8): send('B')
assert node.experiment.ready()
assert int(node.experiment.distinct_mask().sum()) >= 3
call('start')
for i in range(10): send('A')
prior = node.last_result.baseline_live_mass[0]
image_a = node.pub_image.messages[-1].frame.copy()
for i in range(6): send('B')
new = node.last_result.baseline_live_mass[0]
image_b = node.pub_image.messages[-1].frame.copy()
assert prior > .75 and new < .25, (prior, new)
assert not np.array_equal(image_a, image_b)
assert node.pub_live_masses.messages[-1].data[0] < .25
call('reset')
call('save')
assert len(list(OUTPUT.glob('trial_*.csv'))) == 1
assert len(list(OUTPUT.glob('references_*.npz'))) == 1
print(f'PASS: direct ROS-interface stub test: live P(A) {prior:.3f} -> {new:.3f}, '
      'image updated, services responded, CSV/reference files written.')
print(f'Mock output folder: {OUTPUT}')
node.destroy_node()
