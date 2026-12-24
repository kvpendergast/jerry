from setuptools import find_packages, setup

package_name = 'deskbot_face'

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
    description='InsightFace detection and embeddings for Deskbot camera frames.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'face_node = deskbot_face.face_node:main',
            'image_publisher = deskbot_face.image_publisher:main',
        ],
    },
)
