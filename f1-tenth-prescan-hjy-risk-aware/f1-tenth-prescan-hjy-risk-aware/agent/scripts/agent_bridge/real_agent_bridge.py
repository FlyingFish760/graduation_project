# System Imports
import rospy

# Local Imports
from .agent_bridge import AgentBridge

class AgentBridgeReal(AgentBridge):
    """
    Represents the agent bridge for the real vehicle environment. Inherits from AgentBridge 
    and adds specific functionality for controlling the real F1Tenth car.

    Attributes:
        max_speed (float): Maximum speed for the car. This is determined by the 'sloth_mode' parameter.
    """

    def __init__(self):
        """
        Initializes the AgentBridgeReal class by setting up the real car-specific parameters.
        """
        super(AgentBridgeReal, self).__init__()

        # Set the maximum speed based on the 'sloth_mode' parameter
        self.max_speed = rospy.get_param('sloth_speed') if self.sloth_mode else rospy.get_param('vesc_driver/speed_max')

    def step(self, action):
        """
        Executes a control step for the real vehicle by calling the step method from the base class.

        Args:
            action (tuple): A tuple containing the linear and angular velocity commands.
        """
        super(AgentBridgeReal, self).step(action)

    def reset(self):
        """
        Resets the state of the agent. Currently calls the reset method from the base class.
        """
        super(AgentBridgeReal, self).reset()
