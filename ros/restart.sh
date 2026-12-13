#!/bin/bash
# Restart the Twin Wings demo. Usage: restart.sh [likelihood:=ssol|beam_mixture] [drive:=true|false]
# Stops every process a previous launch started (stale bridges or TF publishers
# would publish a second /clock and /tf and make RViz reset constantly).
# The [x]yz patterns keep pkill from matching this script's own command line.
for pat in '[r]os2 launch' '[g]z sim' '[r]viz2' '[m]cl_node.py' '[d]rive_and_occlude.py' \
           '[p]arameter_bridge' '[r]obot_state_publisher' '[s]tatic_transform_publisher' '[r]os_gz_sim/create'; do
  pkill -f "$pat"
done
sleep 3
for pat in '[p]arameter_bridge' '[s]tatic_transform_publisher' '[g]z sim'; do pkill -9 -f "$pat"; done
source /opt/ros/jazzy/setup.bash
export DISPLAY=:1
cd ~/ssol_sim && nohup ros2 launch ros/twin_wings.launch.py "$@" > /tmp/ssol_launch.log 2>&1 &
echo "launched: $*  (log: /tmp/ssol_launch.log)"
