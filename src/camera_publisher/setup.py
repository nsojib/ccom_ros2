from setuptools import find_packages, setup

package_name = 'camera_publisher'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='field',
    maintainer_email='field@ccom.unh.edu',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_publisher = camera_publisher.camera_publisher:main',
            'detector = camera_publisher.detector_node:main',
            'viewer = camera_publisher.viewer_node:main',
            'detection_viewer = camera_publisher.detection_viewer_node:main',
        ],
    },
)
