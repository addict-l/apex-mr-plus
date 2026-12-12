FROM osrf/ros:humble-desktop

ARG DEBIAN_FRONTEND=noninteractive
ARG LIBFRANKA_VERSION=0.9.2
ARG UBUNTU_MIRROR
ARG ROS2_MIRROR

ENV ROS_DISTRO=humble \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PIP_NO_CACHE_DIR=1

# Core build, ROS 2 control, kinematics/collision (Pinocchio + hpp-fcl/coal), Ruckig smoothing, and URDF tools
RUN if [ -n "$UBUNTU_MIRROR" ]; then \
      sed -Ei "s#http://(archive|security)[.]ubuntu[.]com/ubuntu#$UBUNTU_MIRROR#g" /etc/apt/sources.list; \
    fi \
    && if [ -n "$ROS2_MIRROR" ]; then \
      sed -i --follow-symlinks -e "s|^URIs: .*|URIs: $ROS2_MIRROR|" -e 's/^Types:.*/Types: deb/' /etc/apt/sources.list.d/ros2.sources; \
    fi \
    && apt-get -o APT::Update::Error-Mode=any -o Acquire::Retries=2 update \
    && apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    pkg-config \
    clang-tidy \
    liburdfdom-tools \
    libeigen3-dev \
    libyaml-cpp-dev \
    python3-pip \
    python3-pytest \
    python3-tomli \
    python3-yaml \
    python3-numpy \
    python3-scipy \
    python3-colcon-common-extensions \
    python3-rosdep \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-controller-manager \
    ros-humble-joint-trajectory-controller \
    ros-humble-joint-state-broadcaster \
    ros-humble-control-msgs \
    ros-humble-xacro \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-rosbag2 \
    ros-humble-rosbag2-storage-default-plugins \
    ros-humble-launch-testing-ros \
    ros-humble-moveit-resources-panda-description \
    ros-humble-coal \
    ros-humble-pinocchio \
    ros-humble-ruckig \
    && rm -rf /var/lib/apt/lists/*

# Match the Python bindings to Humble's C++ Ruckig release.
RUN python3 -m pip install --no-cache-dir ruckig==0.9.2

SHELL ["/bin/bash", "-c"]
RUN source /opt/ros/humble/setup.bash \
    && python3 -c "import coal, pinocchio, pytest, ruckig, tomli" \
    && check_urdf "$(ros2 pkg prefix --share moveit_resources_panda_description)/urdf/panda.urdf"

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
