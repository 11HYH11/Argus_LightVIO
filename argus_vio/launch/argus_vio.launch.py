# Copyright 2026 Yuhao. MIT License.
"""Launch the Argus VIO node — odometry-only output, no visualization."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('argus_vio')
    default_cfg = os.path.join(pkg_share, 'config', 'calibration.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/cam/image_raw'),
        DeclareLaunchArgument('imu_topic',   default_value='/imu'),
        DeclareLaunchArgument('odom_topic',  default_value='/vio/odometry'),
        DeclareLaunchArgument('global_frame', default_value='global'),
        DeclareLaunchArgument('body_frame',   default_value='imu'),
        DeclareLaunchArgument('config_path',  default_value=default_cfg),

        Node(
            package='argus_vio',
            executable='argus_vio_node',
            name='argus_vio_node',
            output='screen',
            parameters=[{
                'image_topic':  LaunchConfiguration('image_topic'),
                'imu_topic':    LaunchConfiguration('imu_topic'),
                'odom_topic':   LaunchConfiguration('odom_topic'),
                'global_frame': LaunchConfiguration('global_frame'),
                'body_frame':   LaunchConfiguration('body_frame'),
                'config_path':  LaunchConfiguration('config_path'),
            }],
        ),
    ])
