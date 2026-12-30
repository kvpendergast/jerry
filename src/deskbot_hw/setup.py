from setuptools import find_packages, setup

package_name = 'deskbot_hw'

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
    maintainer='Kyle Pendergast',
    maintainer_email='8241296+kvpendergast@users.noreply.github.com',
    description="Pan-tilt servo driver for the desk robot's Raspberry Pi (PCA9685 over I2C).",
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'servo_node = deskbot_hw.servo_node:main'
        ],
    },
)
