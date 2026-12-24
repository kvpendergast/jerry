from setuptools import find_packages, setup

package_name = 'deskbot_sim'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/urdf', ['urdf/head.urdf']),
        ('share/' + package_name + '/launch', ['launch/deskbot.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kvpendergast',
    maintainer_email='8241296+kvpendergast@users.noreply.github.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'leader = deskbot_sim.leader:main',
            'follower = deskbot_sim.follower:main',
            'tracker = deskbot_sim.tracker:main',
            'cube_mover = deskbot_sim.cube_mover:main',
            'servo = deskbot_sim.servo:main',
            'detector = deskbot_sim.detector:main',
            'memory = deskbot_sim.memory:main',
            'brain = deskbot_sim.brain:main',
            'focus = deskbot_sim.focus:main',
        ],
    },
)
