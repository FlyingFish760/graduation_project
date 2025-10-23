# External imports
import rospy
import numpy as np
from geometry_msgs.msg import Point, PoseStamped, Quaternion
from nav_msgs.msg import Path

# Local imports
from tf.transformations import quaternion_from_euler


def set_subscribers(subscriber_list, subscribe=True, timeout=30, queue_size=5):
    instances = []
    for i in range(len(subscriber_list)):
        subscriber = subscriber_list[i]
        topic, msg_type, callback, critical = subscriber
        
        if subscribe:
            sub = rospy.Subscriber(topic, msg_type, callback, queue_size=queue_size)
            instances.append(sub)

        if not critical:
            rospy.logdebug("[%s]: Added non-critical subscriber: %s! (%d/%d)", rospy.get_caller_id(), topic, i+1, len(subscriber_list))
            continue
        
        data = None
        while data is None and not rospy.is_shutdown():
            try:
                rospy.logwarn("[%s]: Trying to connect to critical subscriber: %s! (%d/%d)", rospy.get_caller_id(), topic, i+1, len(subscriber_list))
                data = rospy.wait_for_message(topic, msg_type, timeout)
                if not callback is None:
                    callback(data)
                rospy.logdebug("[%s]:Connected to critical subscriber: %s! (%d/%d)", rospy.get_caller_id(), topic, i+1, len(subscriber_list))
            except:
                continue
    return instances

def create_message(data):

    def create_pose_message(*args):
        pose = PoseStamped()
        pose.header = rospy.Time.now()
        if len(args) == 5:  # Handle (x, y, roll, pitch, yaw) case
            x, y, roll, pitch, yaw = args
            pose.pose.position = Point(x, y, 0)
            [qx, qy, qz, qw] = quaternion_from_euler(roll, pitch, yaw)
            pose.pose.orientation = Quaternion(qx, qy, qz, qw)
        else:
            arg_names = ["x", "y", "z", "roll", "pitch", "yaw"]
            for i, arg in enumerate(args):
                if i < 3:  # positional values
                    setattr(pose.pose.position, arg_names[i], arg)
                else:  # orientation values
                    [qx, qy, qz, qw] = quaternion_from_euler(*args[3:])
                    pose.pose.orientation = Quaternion(qx, qy, qz, qw)
                    break  # No need to iterate further after setting orientation
        return pose

    msg = None
    
    # fill data based on the incoming data format
    if isinstance(data, np.ndarray) and data.ndim == 2:
        msg = Path()
        msg.header = rospy.Time.now()
        for p in data:
            pose = create_pose_message(*p)
            msg.poses.append(pose)
    elif isinstance(data, (list, tuple)) or isinstance(data, np.ndarray) & data.ndim==1:
        if len(data) == 2:  # X, Y
            msg = Point(data[0], data[1], 0)
        elif len(data) == 3:  # X, Y, Z
            msg = Point(data[0], data[1], data[2])
        else:
            rospy.logwarn("[%s]: Unrecognized data point format!", rospy.get_caller_id())
    else:
        rospy.logwarn("[%s]: Unrecognized data format!", rospy.get_caller_id())
    
    return msg