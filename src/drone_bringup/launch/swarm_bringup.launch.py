# src/drone_bringup/launch/swarm_bringup.launch.py
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    common = {
        'use_sim_time': use_sim_time,
        'drone_id': ParameterValue(LaunchConfiguration('drone_id'), value_type=int),
    }
    ekf_config = os.path.join(get_package_share_directory('navigation_brain'), 'config', 'ekf_15state.yaml')
    pushpak_params = os.path.join(get_package_share_directory('drone_bringup'), 'config', 'pushpak_params.yaml')
    # A second YAML loaded after pushpak_params.yaml; only the values it lists change. The default is
    # pushpak_params.yaml itself, so without the argument nothing changes.
    params_overlay = LaunchConfiguration('params_overlay')

    onboard_nodes = [
        Node(package='navigation_brain', executable=exe, name=exe,
             output='screen', parameters=[common])
        for exe in ['altimeter_node', 'vio_bridge_node']
    ]
    ekf = Node(package='robot_localization', executable='ekf_node', name='ekf_node',
               output='screen', parameters=[ekf_config, {'use_sim_time': use_sim_time}])
    brain = Node(package='pushpak_brain', executable='pushpak_brain', name='pushpak_brain',
                 output='screen', parameters=[pushpak_params, params_overlay, common])
    telemetry = Node(package='pushpak_brain', executable='pushpak_telemetry', name='pushpak_telemetry',
                     output='screen', parameters=[pushpak_params, params_overlay, common])
    perception = Node(package='navigation_brain', executable='perception_node', name='perception_node',
                      output='screen', parameters=[pushpak_params, params_overlay, common])
    handshake = Node(package='navigation_brain', executable='arm_takeoff_handshake',
                     name='arm_takeoff_handshake', output='screen',
                     parameters=[{'use_sim_time': use_sim_time}],
                     condition=IfCondition(LaunchConfiguration('auto_takeoff')))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('drone_id'),
        DeclareLaunchArgument('auto_takeoff', default_value='false'),
        DeclareLaunchArgument('params_overlay', default_value=pushpak_params,
                              description='Full path of a YAML loaded after pushpak_params.yaml '
                                          '(for example config/pushpak_params_site.yaml)'),
        ekf,
        brain,
        telemetry,
        perception,
        handshake,
    ] + onboard_nodes)
