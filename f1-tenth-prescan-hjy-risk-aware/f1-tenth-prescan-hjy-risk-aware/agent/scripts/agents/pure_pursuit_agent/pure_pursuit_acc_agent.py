# External imports
import numpy as np
import rospy

# Local imports
from utils.tools import wrap_angle
from agents.pure_pursuit_agent.pure_pursuit_agent import PurePursuitAgent

class PurePursuitACCAgent(PurePursuitAgent):

    def __init__(self,
                 bridge,
                 min_lookahead_distance=0.8,
                 max_lookahead_distance=2.0,
                 wheelbase=0.25,
                 max_reacquire=100.0,
                 waypoint_complete_dist=0.5,
                 max_unaffected_speed=1.2,
                 steering_threshold=0.4,
                 min_headway_break=0.5,
                 min_headway_t=1.0,
                 max_angle=np.deg2rad(90),
                 acc_kp=3.0,
                 acc_ki=0.05,
                 acc_kd=0.04,
                 acc_ilimit=200,
                 dt=1./60.):
        """
        Initialize the `PurePursuitAgentACC` object. This class extends the base PurePursuitAgent class and adds an Automatic Cruise Control logic.

        Parameters:
            bridge (AgentBridge): Interface for communication between the agent and the environment.
            min_lookahead_distance (float): Minimum lookahead distance for the agent to consider a waypoint.
            max_lookahead_distance (float): Maximum lookahead distance for the agent to consider a waypoint.
            wheelbase (float): The distance between the front and rear axles of the agent, used for steering calculations.
            max_reacquire (float): Maximum distance to reacquire a waypoint if lost.
            waypoint_complete_dist (float): Distance threshold to consider a waypoint as passed.
            max_unaffected_speed (float): Maximum speed the agent can travel unaffected by steering.
            steering_threshold (float): Steering angle threshold for speed reduction.
            min_headway_break (float): Minimum safe headway distance to maintain before braking. [m]
            min_headway_t (float): Minimum headway time to be maintained. [sec]

        Returns:
            None
        """
        super(PurePursuitACCAgent, self).__init__(bridge, 
                                                  min_lookahead_distance, 
                                                  max_lookahead_distance, 
                                                  wheelbase, 
                                                  max_reacquire, 
                                                  waypoint_complete_dist, 
                                                  max_unaffected_speed, 
                                                  steering_threshold)
        self.min_headway_break = min_headway_break
        self.min_headway_t = min_headway_t
        self.max_angle = max_angle
        self.integ = 0
        self.prev_meas = 0.0
        self.kp = acc_kp
        self.ki = acc_ki
        self.kd = acc_kd
        self.ilimit = acc_ilimit
        self.dt = dt
        
    def _decide(self, observation):
        """
        Determine the action to take based on the Pure Pursuit algorithm filtered
        by the Adaptive Cruise Control (ACC) extension.

        Parameters:
            observation (dict): The observation received from the environment, containing keys
                                ['self_pos_x', 'self_pos_x', 'self_yaw', 'self_vel',  'lead_dist'].

        Returns:
            tuple: A tuple containing:
                - list: The action to be taken, represented as [speed, steering_angle].
                - dict: Additional data including "lookahead_point".
        """

        # make a copy to avoid loss of data caused by other threads
        observation = observation.copy()

        command, info = super(PurePursuitACCAgent, self)._decide(observation)

        # Extract speed and steering angle
        speed_pp, steering_angle = command

        self_vel = observation['self_vel']
        self_yaw = observation['self_yaw']
        self_yaw = wrap_angle(self_yaw)

        # search observations for all other cars
        obs_list = observation.keys()
        car_list = [obs for obs in obs_list if obs.startswith('car_info')]

        # Filter cars with the same direction as ego vehicle
        dist = np.Inf
        lead_vel = 0.0
        for car in car_list:
            car_azimuth = observation[car]['azimuth']
            car_dist = observation[car]['distance']
            car_vel = observation[car]['vel']
            # print(car_vel)
            rospy.logdebug_throttle(0.2, '[%s] Self Yaw:%.2f, car_azimuth:%.2f' % (self.__class__.__name__, self_yaw, car_azimuth))
            if abs(wrap_angle(self_yaw - car_azimuth)) <= self.max_angle/2:
                if car_dist <= dist:
                    dist = car_dist
                    lead_vel = car_vel
    

        ref = self.min_headway_break + self.min_headway_t*self_vel
        if dist > ref:   # control speed
            speed = speed_pp
            acc_case = 'speed_pp'
        else:                               # control spacing
            acc_case = 'filtered'
            # dist_error = (self.min_headway_break - dist)
            dist_error = (ref - dist)
            
            # P control
            out_p = self.kp*dist_error

            # I control
            self.integ += self.dt*dist_error
            self.integ = min(self.ilimit, max(-self.ilimit, self.integ))
            out_i = self.ki*self.integ

            # D control
            deriv = -(dist - self.prev_meas)/self.dt
            out_d = self.kd*deriv

            pid_out = -(out_p + out_i + out_d)
            # Update previous measurement
            self.prev_meas = dist

            speed = speed_pp + pid_out

            speed = np.clip(speed, 0.0, speed_pp)

            rospy.logdebug_throttle(0.2, '[%s] ACC step:%.2f, ACC control speed:%.2f' % (self.__class__.__name__, pid_out, speed))

        rospy.logdebug_throttle(0.2, '[%s] speed_pp:%.2f, speed: %.2f, ref: %.2f, lead_dist: %.2f, lead_speed: %.2f, case:%s'
                                % (self.__class__.__name__, speed_pp, speed, ref, dist, lead_vel, acc_case))

        # # Current TTC (Time to collision)
        # ttc = dist / self_vel

        # # Computing velocity inputs:
        # # if (dist > self.min_headway_break) and (ttc > 2*self.min_headway_t):    # if lead vehicle out of dist & TTC is more than two seconds, maintain unaffected speed.
        # #     speed = speed_pp
        # #     acc_case = 'speed_pp'
        # # elif (ttc < self.min_headway_t):                                        # emergency case, stop ASAP.
        # #     speed = 0
        # #     acc_case = 'speed_brake'
        # # else:                                                                   # follow the vehicle in front at same speed.
        # # #elif (dist < self.min_headway_break):
        # #     speed = min(lead_vel, speed_pp)
        # #     acc_case = 'speed_filtered'

        
        # if dist > self.min_headway_break:   # control speed
        #     speed = speed_pp
        #     acc_case = 'speed_pp'
        # else:                               # control spacing
        #     acc_case = 'filtered'
        #     dist_error = (self.min_headway_break - dist)
            
        #     # P control
        #     out_p = self.kp*dist_error

        #     # I control
        #     self.integ += self.dt*dist_error
        #     self.integ = min(self.ilimit, max(-self.ilimit, self.integ))
        #     out_i = self.ki*self.integ

        #     # D control
        #     deriv = -(dist - self.prev_meas)/self.dt
        #     out_d = self.kd*deriv

        #     pid_out = -(out_p + out_i + out_d)
        #     # Update previous measurement
        #     self.prev_meas = dist

        #     speed = speed_pp + pid_out
        #     rospy.logdebug_throttle(0.2, '[%s] ACC step:%.2f, ACC control speed:%.2f' % (self.__class__.__name__, pid_out, speed))


        # rospy.logdebug_throttle(0.2, '[%s] TTC:%.2f, speed_pp:%.2f, speed: %.2f, lead_dist: %.2f, lead_speed: %.2f, case:%s'
        #                         % (self.__class__.__name__, ttc, speed_pp, speed, dist, lead_vel, acc_case))
        
        command = [speed, steering_angle]
        info_ = {}
        info_.update(info)
        return command, info_
        