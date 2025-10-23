# System Libraries
from __future__ import print_function
import sys; print(sys.version)
import time

# External Libraries
import numpy as np
import rospy
from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import ColorRGBA, Bool, String
from visualization_msgs.msg import Marker
from tf.transformations import euler_from_quaternion
from tf import TransformBroadcaster

# Local Libraries
from utils.tools import wrap_angle
from utils.rostools import set_subscribers, create_message

class AgentBridge(object):
    """
    `AgentBridge` manages the communication between the agent and the ROS environment,
    handling sensory data reception, command execution, and managing publishers/subscribers.

    Attributes:
        agent_name (str): Name of the agent type, e.g., 'pure_pursuit'.
        max_fps (int): Maximum frames per second for controlling the agent.
        num_visible_wpts (int): Number of visible waypoints to be shown to the agent.
        safety (bool): Indicates if the safety system is active.
        offline (bool): Specifies if the system is running in offline mode.
        init_delay (float): Delay before the agent starts its main loop.
        sloth_mode (bool): Enables a slow mode for testing/debugging.
        min_steering_angle (float): Minimum allowed steering angle.
        max_steering_angle (float): Maximum allowed steering angle.
        observation (dict): Holds the agent's current state observations.
        done (bool): Indicates if the episode or mission has been completed.
        system_ready (bool): Indicates readiness of the system, waiting for PreScan or other setups.
        emergency_flag (bool): Flags an emergency state based on ROS topic data.
        prev_emergency_flag (bool): Stores the previous state of the emergency flag.
        emergency_activations (int): Counter for emergency activations, useful for diagnostics.
        pub_drive (rospy.Publisher): Publisher for driving commands (Twist messages).
        pubs_custom (dict): Dictionary of custom publishers for various data points.
        br (TransformBroadcaster): Manages frame transformations for ROS.
        waypoints (numpy.ndarray): Array of waypoints for navigation.
        air_sensor_timeout (float): Timeout for air sensor data to manage stale information.
        air_sensor_last_updated (float): Timestamp of the last air sensor data update.
    """

    def __init__(self):
        """
        Initializes the AgentBridge by loading ROS parameters, setting up publishers and subscribers,
        and loading waypoints if required.
        """

        # General parameters
        self.agent_name = rospy.get_param('agent')
        self.max_fps = rospy.get_param('max_fps')
        self.num_visible_wpts = rospy.get_param("visible_waypoints")
        self.safety = rospy.get_param("safety")
        self.offline = rospy.get_param("offline")
        self.init_delay = rospy.get_param("init_delay")
        
        # Speed parameters
        self.sloth_mode = rospy.get_param('sloth_mode', default=False)
        self.min_steering_angle = -1
        self.max_steering_angle = 1

        # Agent State
        self.observation = {}
        self.done = False
        self.system_ready = False
        self.emergency_flag = False
        self.prev_emergency_flag = False
        self.emergency_activations = 0

        # Publisher for driving commands
        if self.safety:
            self.pub_drive = rospy.Publisher(rospy.get_param('drive_raw_topic'), Twist, queue_size=1)
        else:
            self.pub_drive = rospy.Publisher(rospy.get_param('drive_final_topic'), Twist, queue_size=1)

        self.pubs_custom = {}
        self.br = TransformBroadcaster()

        # Waypoints Initialization for Pure Pursuit Controller
        if self.agent_name in ['pure_pursuit', 'pure_pursuit_acc']:
            path_msg = rospy.wait_for_message(rospy.get_param('path_topic'), Path, timeout=180)

            if path_msg is None:
                rospy.logerr("No path message received!")
                rospy.signal_shutdown()
            
            _wp_list = [[pose.pose.position.x, pose.pose.position.y, pose.pose.position.z] for pose in path_msg.poses]
            self.waypoints = np.array(_wp_list)
            self.observation['waypoints'] = self.waypoints
            rospy.loginfo("[%s]: Path from PreScan received successfully!", self.__class__.__name__)

        # Set up subscribers for sensory data
        subs = set_subscribers([
            (rospy.get_param('odom_topic'), Odometry, self._odom_callback, True),
            (rospy.get_param('emergency_flag_topic'), Bool, self._emergency_flag_callback, False)
        ], subscribe=True)

        if self.agent_name == 'pure_pursuit_acc':
            subs.extend(set_subscribers([
                (rospy.get_param('air_sensor_topic'), String, self._air_sensor_callback, False)
            ], subscribe=True))
            self.air_sensor_timeout = rospy.get_param('air_sensor_timeout')
            self.air_sensor_last_updated = time.time()
            rospy.Timer(rospy.Duration(0.1), self._check_air_sensor_timeout)

        # Offline Mode
        if self.offline:
            self.system_ready = True
        else:
            set_subscribers([
                (rospy.get_param('prescan_status_topic'), Bool, self._prescan_status_callback, True)
            ], subscribe=True)
        self.system_ready = True

        rospy.loginfo(self.__class__.__name__ + " initialization complete!")

    # -- Private Callback Methods

    def _odom_callback(self, msg):
        """
        Callback to handle Odometry messages for position and orientation data.

        Args:
            msg (Odometry): Received Odometry message with position and velocity data.
        """
        self.observation["self_pos_x"] = msg.pose.pose.position.x
        self.observation["self_pos_y"] = msg.pose.pose.position.y

        speed_x = msg.twist.twist.linear.x
        speed_y = msg.twist.twist.linear.y
        self.speed = np.linalg.norm([speed_x, speed_y])
        self.observation["self_vel"] = self.speed
        self.rotation = msg.pose.pose.orientation
        _, _, self.observation["self_yaw"] = euler_from_quaternion(
            [self.rotation.x, self.rotation.y, self.rotation.z, self.rotation.w])

        # Publish transformation for relative frame
        self.br.sendTransform(
            (msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z),
            (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w),
            rospy.Time.now(),
            "base_link",  # Child frame (destination)
            "map"         # Source frame
        )

    def _air_sensor_callback(self, msg):
        """
        Callback for processing air sensor data related to other vehicles (like pedestrians or other drivers).
        This data can include the detected object's ID, distance, velocity, and heading, allowing the agent 
        to make adjustments based on nearby obstacles.

        Args:
            msg (String): Air sensor message containing data about detected objects.
        """
        car_info = eval(msg.data.split('\0', 1)[0]) # Parse the incoming data
        car_id = car_info['id']
        car_distance = car_info['range']
        car_velocity = car_info['vel']
        car_azimuth = wrap_angle(np.deg2rad(car_info['heading']) - np.pi / 2)

        rospy.logwarn_throttle(0.2, "[%s] Warning! %s detected %.2fm away, with speed:%.2fm/s, azimuth:%.2fdeg.",
                               self.__class__.__name__, car_id, car_distance, car_velocity, np.rad2deg(car_azimuth))
        
        # Only process objects with IDs starting with 'car'
        if not car_id.startswith('car'):
            return

        # Store detected car information in the observation dictionary
        self.observation['car_info_' + car_id] = {
            "distance": car_distance,
            "azimuth": car_azimuth,
            "vel": car_velocity
        }
        self.air_sensor_last_updated = time.time()

    def _emergency_flag_callback(self, msg):
        """
        Callback for receiving and processing the emergency flag messages. Updates the agent's emergency status
        and counts activations when transitioning from non-emergency to emergency states.

        Args:
            msg (Bool): Emergency flag message.
        """
        self.prev_emergency_flag = self.emergency_flag
        self.emergency_flag = msg.data

        if not self.prev_emergency_flag and self.emergency_flag:
            self.emergency_activations += 1

    def _prescan_status_callback(self, msg):
        """
        Callback for receiving PreScan status messages indicating system readiness.
        Sets the system_ready flag to True when PreScan is fully initialized.

        Args:
            msg (Bool): PreScan status message.
        """
        self.system_ready = msg.data

    def _check_air_sensor_timeout(self, event):
        """
        Periodically checks if air sensor data has timed out. If the data is outdated, removes
        the information to prevent the agent from acting on stale information.

        Args:
            event (rospy.TimerEvent): Timer event triggering this check.
        """
        if time.time() - self.air_sensor_last_updated > self.air_sensor_timeout:
            for ob in list(self.observation):
                if ob.startswith('car_info'):
                    rospy.logwarn('Removing obsolete air sensor data')
                    del self.observation[ob]

    # --- Public Methods

    def setup_custom_publishers(self, info):
        """
        Creates custom publishers for topics specified in the info dictionary. This allows the agent
        to broadcast additional telemetry or debug data as needed.

        Args:
            info (dict): Dictionary where keys are topic names and values are message types.
        """
        for k, v in info.items():
            self.pubs_custom[k] = rospy.Publisher(name='/' + k, data_class=v, queue_size=1, latch=True)

    def step(self, action):
        """
        Publishes the driving command to the `pub_drive` topic. Converts the action
        (speed and steering angle) to a Twist message for ROS control of the vehicle.

        Args:
            action (tuple): Tuple containing linear and angular velocity (e.g., [speed, steering_angle]).
        """
        msg = Twist()
        msg.linear.x = float(action[0])
        msg.angular.z = float(action[1])
        self.pub_drive.publish(msg)

    def broadcast(self, info):
        """
        Broadcasts information on custom publishers, allowing the agent to send extra data
        (e.g., debug information) over ROS topics.

        Args:
            info (dict): Dictionary where keys are topic names and values are data to be published.
        """
        for k, v in info.items():
            msg = create_message(v)
            self.pubs_custom[k].publish(msg)

    def visualize_lookahead(self, lookahead_point):
        """
        Visualizes the lookahead point for the agent's path-following algorithm using a Marker.
        The lookahead point helps in debugging path tracking and waypoint following behaviors.

        Args:
            lookahead_point (tuple or None): Coordinates of the lookahead point (x, y). 
                                             If None, skips visualization.
        """
        if lookahead_point is None:
            rospy.logdebug('[%s] Visualization ignored, no lookahead point given!', self.__class__.__name__)
            return

        m = Marker()
        m.header.frame_id = "map"
        m.id = 1
        m.type = Marker.POINTS
        m.action = Marker.ADD

        m.scale.x = 0.2
        m.scale.y = 0.2
        m.scale.z = 0.2

        m.color = ColorRGBA(0, 1, 1, 1)  # Cyan
        m.lifetime = rospy.Duration(0.1)
        
        p = Point()
        p.x = lookahead_point[0]
        p.y = lookahead_point[1]
        p.z = 0.05
        m.points.append(p)
            
        self.pub_viz_lookahead.publish(m)
