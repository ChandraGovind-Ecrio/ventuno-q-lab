from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='mini_fsd', executable='sim_node', name='sim_node', output='screen'),
        Node(package='mini_fsd', executable='perception_node', name='perception_node', output='screen'),
        Node(package='mini_fsd', executable='mode_mux', name='mode_mux', output='screen'),
        Node(package='mini_fsd', executable='fsd_node', name='fsd_node', output='screen'),
        Node(package='rosbridge_server', executable='rosbridge_websocket', name='rosbridge_websocket',
             parameters=[{'port': 9090, 'address': '0.0.0.0'}], output='screen'),
        Node(package='rosapi', executable='rosapi_node', name='rosapi', output='screen'),
    ])
