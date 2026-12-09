from glob import glob
from setuptools import setup

name = 'ssol_mbot_demo'
setup(
    name=name,
    version='0.3.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', glob('launch/*.launch.py')),
        ('share/' + name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AOE4984 Team',
    maintainer_email='student@example.invalid',
    description='Responsive live stationary mBot LiDAR comparison of BeamMixture and SSOL',
    license='Proprietary (class project)',
    entry_points={'console_scripts': ['ssol_demo = ssol_mbot_demo.demo_node:main']},
)
