import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'cv_franka_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Graham Clifford',
    maintainer_email='gclifford@u.northwestern.edu',
    description='Teleoperate a Franka robot with hand tracking: hand pose and gestures '
                'are converted into twist commands for a Cartesian impedance controller.',
    license='APLv2',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'cv_franka_bridge = cv_franka_bridge.cv_franka_bridge:main',
        ],
    },
)
