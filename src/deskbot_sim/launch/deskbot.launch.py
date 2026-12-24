import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

URDF = os.path.expanduser('~/projects/ros2_ws/src/deskbot_sim/urdf/head.urdf')

def box_sdf(name, x, y, z, rgb):
    """Same gz EntityFactory string the red box already uses. Static, so only red moves."""
    return (
        f'sdf: "<?xml version=\\"1.0\\"?><sdf version=\\"1.6\\"><model name=\\"{name}\\">'
        f'<static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name=\\"link\\">'
        f'<visual name=\\"v\\"><geometry><box><size>0.2 0.2 0.2</size></box></geometry>'
        f'<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material>'
        f'</visual></link></model></sdf>"'
    )


# Red stays in front of the camera. Blue is at y=0.6, past the ~1.085 rad FOV
# at x=0.5 (half-width about 0.30 m), so it is out of the initial view.
RED_BOX = box_sdf('red_box', 0.5, 0, 0.1, '1 0 0')
BLUE_BOX = box_sdf('blue_box', 0.5, 0.6, 0.1, '0 0 1')


def generate_launch_description():
    gz_launch = os.path.join(
        get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={'gz_args': '-r empty.sdf'}.items(),
    )

    spawn_head = Node(
        package='ros_gz_sim', executable='create',
        arguments=['-file', URDF, '-name', 'deskbot_head'],
    )

    def spawn(sdf):
        return ExecuteProcess(cmd=[
            'gz', 'service', '-s', '/world/empty/create',
            '--reqtype', 'gz.msgs.EntityFactory', '--reptype', 'gz.msgs.Boolean',
            '--timeout', '2000', '--req', sdf,
        ])

    spawn_box = TimerAction(period=5.0, actions=[spawn(RED_BOX), spawn(BLUE_BOX)])

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        arguments=[
            '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/servo/pan@std_msgs/msg/Float64]gz.msgs.Double',
            '/servo/tilt@std_msgs/msg/Float64]gz.msgs.Double',
        ],
    )

    tracker = Node(package='deskbot_sim', executable='tracker', output='screen')
    servo = Node(package='deskbot_sim', executable='servo', output='screen')
    detector = Node(package='deskbot_sim', executable='detector', output='screen')
    memory = Node(package='deskbot_sim', executable='memory', output='screen')
    brain = Node(package='deskbot_sim', executable='brain', output='screen')
    # /focus_on is the long-running action. /focus is only the tracker's follow/hold switch.
    focus = Node(package='deskbot_sim', executable='focus', output='screen')

    # Box is created at t=5. Start moving it once that service call has landed.
    cube_mover = TimerAction(period=6.0, actions=[
        Node(package='deskbot_sim', executable='cube_mover', output='screen'),
    ])

    return LaunchDescription([
        gazebo, spawn_head, spawn_box, bridge, tracker, servo,
        detector, memory, brain, focus, cube_mover,
    ])
