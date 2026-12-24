from setuptools import find_packages, setup

package_name = 'deskbot_memory'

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
    description='Face tracks and a SQLite store of people for Deskbot.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'memory_node = deskbot_memory.memory_node:main',
        ],
    },
)
