# ============================================================
# Dockerfile: Isaac Sim 5.1 + C++ + OpenCV + Eigen + PCL
# GPU-enabled environment for Task 3 / Task 4
# Compatible with Isaac Sim 5.1 base image on Ubuntu Noble
# ============================================================

FROM nvcr.io/nvidia/isaac-sim:5.1.0

USER root
SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive
ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

# Needed for Ubuntu 24.04 Python pip behavior
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV ROS_DISTRO=jazzy

WORKDIR /workspace

# ------------------------------------------------------------
# System + C++ + OpenCV + PCL + Eigen dependencies
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    git \
    nano \
    vim \
    htop \
    tree \
    unzip \
    zip \
    tar \
    bash-completion \
    software-properties-common \
    lsb-release \
    gnupg2 \
    net-tools \
    iputils-ping \
    x11-apps \
    xdg-utils \
    mesa-utils \
    \
    build-essential \
    gcc \
    g++ \
    gdb \
    make \
    cmake \
    cmake-curses-gui \
    ninja-build \
    pkg-config \
    \
    locales \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-venv \
    python3-numpy \
    python3-opencv \
    \
    libopencv-dev \
    libeigen3-dev \
    libpcl-dev \
    libboost-all-dev \
    libyaml-cpp-dev \
    libflann-dev \
    libceres-dev \
    \
    libgl1 \
    libglib2.0-0 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libxtst6 \
    libxi6 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxcomposite1 \
    libasound2t64 \
    libpulse0 \
    && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US en_US.UTF-8 && \
    update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

# ------------------------------------------------------------
# ROS 2 Jazzy for Ubuntu 24.04 (Noble)
# ------------------------------------------------------------
RUN set -eux; \
    add-apt-repository universe; \
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
        sed -i 's/^Suites:.*/Suites: noble noble-updates noble-backports/' /etc/apt/sources.list.d/ubuntu.sources; \
    fi; \
    apt-get clean; \
    apt-get update; \
    apt-get full-upgrade -y; \
    export ROS_APT_SOURCE_VERSION="$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F 'tag_name' | awk -F'\"' '{print $4}')"; \
    curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"; \
    dpkg -i /tmp/ros2-apt-source.deb; \
    rm -f /tmp/ros2-apt-source.deb; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ros-dev-tools \
        ros-jazzy-desktop \
        ros-jazzy-joint-state-publisher \
        ros-jazzy-joint-state-publisher-gui \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-xacro; \
    rosdep init || true; \
    rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# Python packages for image comparison / debugging
# Do not install opencv-python here because python3-opencv is already installed by apt.
# ------------------------------------------------------------
RUN python3 -m pip install --no-cache-dir --break-system-packages \
    numpy==1.26.4 \
    scipy \
    matplotlib \
    pillow \
    scikit-image \
    scikit-learn \
    tqdm \
    pyyaml

# ------------------------------------------------------------
# Environment check helper
# ------------------------------------------------------------
RUN cat <<'EOF' > /usr/local/bin/check_env
#!/bin/bash
set -e

echo "========== GPU =========="
nvidia-smi || true

echo ""
echo "========== OS =========="
cat /etc/os-release || true

echo ""
echo "========== Compiler =========="
gcc --version | head -n 1
g++ --version | head -n 1
cmake --version | head -n 1

echo ""
echo "========== OpenCV =========="
pkg-config --modversion opencv4 || true
python3 -c "import cv2; print('python cv2:', cv2.__version__)" || true

echo ""
echo "========== PCL =========="
pkg-config --modversion pcl_common || true

echo ""
echo "========== Eigen =========="
dpkg -s libeigen3-dev | grep Version || true

echo ""
echo "========== Isaac Sim =========="
ls /isaac-sim 2>/dev/null | head || true

echo ""
echo "========== ROS 2 =========="
ls /opt/ros 2>/dev/null || true
dpkg -s ros-jazzy-ros-base | grep Version || true
if [ -f /opt/ros/jazzy/setup.bash ]; then
  source /opt/ros/jazzy/setup.bash
  command -v ros2 || true
fi

echo ""
echo "Environment check finished."
EOF

RUN cat <<'EOF' > /usr/local/bin/isaac
#!/bin/bash
set -e
cd /isaac-sim
exec ./runapp.sh --/rtx/verifyDriverVersion/enabled=false "$@"
EOF

RUN cat <<'EOF' > /usr/local/bin/isaac-python
#!/bin/bash
set -e

orig_cwd="$(pwd)"

if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
  script_path="$1"
  shift

  if [ "${script_path#/}" = "$script_path" ] && [ -e "$orig_cwd/$script_path" ]; then
    script_path="$orig_cwd/$script_path"
  fi

  cd /isaac-sim
  exec ./python.sh "$script_path" "$@"
fi

cd /isaac-sim
exec ./python.sh "$@"
EOF

RUN chmod +x /usr/local/bin/check_env /usr/local/bin/isaac /usr/local/bin/isaac-python

# ------------------------------------------------------------
# Helpful aliases
# ------------------------------------------------------------
RUN echo "alias ll='ls -alF'" >> /root/.bashrc && \
    echo "alias check_env='/usr/local/bin/check_env'" >> /root/.bashrc && \
    echo "[ -f /opt/ros/jazzy/setup.bash ] && source /opt/ros/jazzy/setup.bash" >> /root/.bashrc

# Override the Isaac Sim base image's headless entrypoint so this image
# behaves like a dev shell by default.
ENTRYPOINT ["/bin/bash"]
CMD ["-l"]
