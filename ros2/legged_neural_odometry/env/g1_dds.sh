# G1 PC2 DDS settings, copied from /home/unitree/unitree_ros2/setup.sh.
# Source this after /opt/ros/humble/setup.bash. It does not source that file,
# so the package does not depend on the unitree home directory.
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="enP8p1s0"/></Interfaces></General></Domain></CycloneDDS>'
