# ROS 2 Jazzy: 2D robot sim + mode mux + FSD planner + rosbridge websocket (port 9090)
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-rosbridge-server ros-jazzy-rosapi python3-numpy python3-yaml \
        python3-colcon-common-extensions wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ros_ws
COPY ros_ws/src src
RUN . /opt/ros/jazzy/setup.sh && colcon build --event-handlers console_direct+ \
    && rm -rf build log

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "mini_fsd", "bringup.launch.py"]
