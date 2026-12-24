from setuptools import find_packages, setup

package_name = 'deskbot_attention'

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
    maintainer='kvpendergast',
    maintainer_email='8241296+kvpendergast@users.noreply.github.com',
    description='Gaze and attention for the Deskbot camera head.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'gaze_node = deskbot_attention.gaze_node:main',
            'attention_node = deskbot_attention.attention_node:main',
        ],
    },
)
