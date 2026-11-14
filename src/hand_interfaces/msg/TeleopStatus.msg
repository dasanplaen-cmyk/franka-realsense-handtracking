# State of the hand teleoperation, published by cv_franka_bridge and drawn by handcv
# on /cv_image.
std_msgs/Header header

# DISARMED, CLUTCH, TRACKING or HOLD
string state

# The robot is being commanded to move (commanded speed above a small threshold).
bool moving
float32 speed           # commanded linear speed [m/s]

# Gesture currently being held and the action it triggers once held long enough.
string gesture
string action           # empty when the gesture triggers nothing in the current state
float32 progress        # 0..1, the action is triggered at 1

# OPEN, CLOSED or UNKNOWN
string gripper
