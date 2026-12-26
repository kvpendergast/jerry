import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# face_node's console script is /usr/bin/env python3 and needs NumPy 1.26
# from ~/projects/ros2_ws/.venv. Do not activate the venv from this file.
if not os.environ.get('VIRTUAL_ENV'):
    get_logger('deskbot_bringup').warning(
        'Activate ~/projects/ros2_ws/.venv first')


def generate_launch_description():
    attention_arg = DeclareLaunchArgument(
        'attention',
        default_value='false',
        description='Start gaze_node and attention_node when true.',
    )
    voice_arg = DeclareLaunchArgument(
        'voice',
        default_value='false',
        description='Start deskbot_voice voice_node (WebSocket audio on port 8765) when true.',
    )
    model_arg = DeclareLaunchArgument(
        'model',
        default_value='',
        description='PydanticAI model string. Empty keeps DESKBOT_MODEL or xai:grok-4.3.',
    )
    base_url_arg = DeclareLaunchArgument(
        'base_url',
        default_value='',
        description='Optional OpenAI-compatible or Ollama base URL.',
    )
    face = Node(
        package='deskbot_face',
        executable='face_node',
        output='screen',
    )
    memory = Node(
        package='deskbot_memory',
        executable='memory_node',
        output='screen',
    )
    brain = Node(
        package='deskbot_chat',
        executable='brain_node',
        output='screen',
        parameters=[{
            'model': LaunchConfiguration('model'),
            'base_url': LaunchConfiguration('base_url'),
        }],
    )
    # Off unless the launch is given attention:=true. gaze publishes /pan_cmd.
    gaze = Node(
        package='deskbot_attention',
        executable='gaze_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('attention')),
    )
    attention = Node(
        package='deskbot_attention',
        executable='attention_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('attention')),
    )
    # Off unless the launch is given voice:=true. voice_node serves ws://0.0.0.0:8765.
    voice = Node(
        package='deskbot_voice',
        executable='voice_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('voice')),
    )
    return LaunchDescription([
        attention_arg, voice_arg, model_arg, base_url_arg,
        face, memory, brain, gaze, attention, voice])
