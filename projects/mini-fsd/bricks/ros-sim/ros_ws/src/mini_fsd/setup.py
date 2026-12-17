import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'mini_fsd'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'weights'), glob('weights/*.npz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mini-fsd',
    maintainer_email='none@example.com',
    description='Mini FSD proof of concept',
    license='MPL-2.0',
    entry_points={
        'console_scripts': [
            'sim_node = mini_fsd.sim_node:main',
            'perception_node = mini_fsd.perception_node:main',
            'dataset_recorder = mini_fsd.recorder_node:main',
            'mode_mux = mini_fsd.mode_mux:main',
            'fsd_node = mini_fsd.fsd_node:main',
        ],
    },
)
