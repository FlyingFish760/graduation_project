# External Imports
from tkinter.constants import FALSE
import numpy as np
import rospy
import os
import json
import sys
import cv2

from vision_msgs.msg import Detection2DArray

# # Add the directory containing the local imports to the system path
# script_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Get scripts directory
# if script_dir not in sys.path:
#     sys.path.insert(0, script_dir)
#     print("sys.path:", sys.path)

# Local Imports
from agents.agent import Agent
from agents.risk_aware_agent.abstraction.MDP import MDP
from agents.risk_aware_agent.abstraction.abstraction import Abstraction
from agents.risk_aware_agent.abstraction.prod_MDP import Prod_MDP
from agents.risk_aware_agent.risk_LP.ltl_risk_LP import Risk_LTL_LP
from agents.risk_aware_agent.specification.prod_auto import Product
from agents.risk_aware_agent.specification.specification import LTL_Spec
from agents.risk_aware_agent.sim.controller import MPC
from config.ros import DEBUG_FREQ, WARN_FREQ, RosMessageType
from agents.pure_pursuit_agent.pure_pursuit_helper import get_actuation
from utils.tools import wrap_angle


PRESCAN_POS_SCALE = 1
OBJECT_SIZES = {'sign_height': 2.5}
DETECT_CONF_THRESHOLD = 0.5
OBJECT_CLS_SPEED_LIMIT_MAP = {
    1: 20,
    2: 30,
    3: 50
}

class RiskAwareAgent(Agent):
    def __init__(self, bridge):
        super(RiskAwareAgent, self).__init__(bridge)

        # Camera parameters
        self.f = 7.5   # focal length (mm)
        self.h_pixel = 600   # image vertical pixels
        self.h_sensor = 4.8   # sensor vertical size (mm)
        self.h_mm_per_pixel = self.h_sensor / self.h_pixel   # vertical pixel size (mm)

        # ---------- MPD System (Abstraction) --------------------
        # costruct MDP
        self.region_size = (50, 20)
        self.region_res = (10,4)  
        self.max_speed = 4
        self.speed_res = 1
        
        self.label_func = {(40, 50, 16, 20, 0, self.max_speed): "t",
                    (0, 50, 0, 20, self.max_speed, self.max_speed + self.speed_res): "h"}   # "h" for too high speed (exceeds max speed)
        
        # Init ego car states
        init_observation = self.bridge.observation
        pos_x = max((init_observation['self_pos_x'] * PRESCAN_POS_SCALE), 0)  # use max() here due to the small deviation of the Prescan data
        pos_y = init_observation['self_pos_y'] * PRESCAN_POS_SCALE
        yaw = init_observation['self_yaw']           
        velocity = init_observation["self_vel"]     
        self.ego_state = np.array([pos_x, pos_y, yaw, velocity])

        self.abs_model = Abstraction(self.region_size, self.region_res, self.max_speed, self.speed_res, self.ego_state, self.label_func)

        # ---------- Specification Define --------------------
        self.safe_frag = LTL_Spec("G(~o) & G(~s) & G(~h)", AP_set=['o', 's', 'h'])  
        self.scltl_frag = LTL_Spec("F(t)", AP_set=['t'])
        self.cost_func = {'o': 5, 's': 3, 'h': 30}  

        # ---------- Product automaton --------------------
        mdp_sys = self.abs_model.MDP
        self.prod_auto = Product(mdp_sys, self.scltl_frag.dfa, self.safe_frag.dfa)

        # ---------- MPC --------------------
        self.params = {"dt": self.agent_update_period, "WB": rospy.get_param("wheel_base")}
        self.mpc_con = MPC(self.params, horizon_steps=5)

        # ---------- Other initialization --------------------
        # Initial product MDP state (the first state does not matter;
        #  the second state is the initial state of the cs DFA;
        #  the third state is the initial state of the safety DFA)
        self.prod_state = (0, 1, 1)   

        # Next target state
        self.first_decision_made = False
        self.target_state_sys = None
        self.target_abs_state_sys = None

        # If control policy is ready
        self.policy_ready = False

        # (Run offline, please put the dir of the file "optimal_policy_risk_aware2.npy" in the line below)
        # (Run online, please comment out the four lines below)
        # ---------- Optimal policy-------------------
        policy_path = ""   
        self.optimal_policy = np.load(policy_path)
        self.policy_ready = True 

        # (Run online: uncomment the three lines below)
        # # Set up subscribers and publishes
        # self.detected_objects = set()
        # self.sub_detection = rospy.Subscriber("/detections", Detection2DArray, self.detect_callback)

        
    def objects_detected_changed(self, detection_msg):
        changed = False

        # Obtain objects in the current view
        detected_object_cur = set()
        for det in detection_msg.detections:
            # Obtain object class
            obj_cls = det.results[0].id
            detected_object_cur.add(obj_cls)

        # Determine if the detected objects changed
        if detected_object_cur != self.detected_objects:
            self.detected_objects = detected_object_cur
            changed = True

        return changed
            

    def detect_callback(self, msg):
        if self.objects_detected_changed(msg):
            self.policy_ready = False

            # Update MDP labels
            for det in msg.detections:
                # obtain detection confidence
                conf = det.results[0].score
                if conf < DETECT_CONF_THRESHOLD: continue

                # Obtain object class
                obj_cls = det.results[0].id

                # Estimate the depth distance to the object
                image_height = det.bbox.size_y
                object_height = OBJECT_SIZES["sign_height"]
                distance = object_height * self.f / (image_height * self.h_mm_per_pixel)

                # Update the MDP labels
                speed_limit = OBJECT_CLS_SPEED_LIMIT_MAP[obj_cls]
                v_limit = speed_limit / 10
                x1 = distance
                x2 = self.region_size[0]
                y1 = 0
                y2 = self.region_size[1]
                v1 = v_limit
                v2 = self.max_speed
                label_region = (x1, x2, y1, y2, v1, v2)
                self.label_func[label_region] = 's'
                self.abs_model.update_labels(self.label_func)

            # Generate new control policy
            self.generate_control_policy()
            self.policy_ready = True    
        return

    def generate_control_policy(self):
        print("---Generating control policy---")

        self.first_decision_made = False   # Reset the decision status

        mdp_sys = self.abs_model.MDP
        self.prod_auto = Product(mdp_sys, self.scltl_frag.dfa, self.safe_frag.dfa)
        LP_prob = Risk_LTL_LP(self.abs_model, self.prod_auto)

        P_matrix = self.prod_auto.prod_transitions
        cost_map = self.prod_auto.gen_cost_map(self.cost_func, self.abs_model)
        abs_state_sys = self.abs_model.get_abs_state(self.ego_state)
        abs_state_sys_index = self.abs_model.get_state_index(abs_state_sys)
        prod_state_index, self.prod_state  = self.prod_auto.update_prod_state(abs_state_sys_index, self.prod_state)
        self.occ_measure = LP_prob.solve(P_matrix, cost_map, prod_state_index,
                                    self.prod_auto.accepting_states, None)
        self.optimal_policy, Z = LP_prob.extract(self.occ_measure)

        print("---Control policy generated---")

    def cal_target_ref(self, target_abs_state):
        target_ref_0 = target_abs_state[0] * self.region_res[0] + self.region_res[0] / 2
        target_ref_1 = target_abs_state[1] * self.region_res[1] + self.region_res[1] / 2 
        target_ref_2 = target_abs_state[2] * self.speed_res + self.speed_res / 2
        return np.array([target_ref_0, target_ref_1, target_ref_2])

    def action_to_state_transition(self, action):
        '''
        action: (m, s). m is the movement action, s is the speeding action. 
        m in {'l', 'r', 'f'}, s in {'a', 'd', 'c'}.

        return: delta_state = (delta_r, delta_ey, delta_v)
        '''
        delta_state = np.array([0, 0, 0])

        # movement action
        delta_state[0] = 1
        if action[0] == 'l':
            delta_state[1] = 1
        elif action[0] == 'r':
            delta_state[1] = -1
        elif action[0] == 'f':
            delta_state[1] = 0

        # speeding action
        if action[1] == 'a':
            delta_state[2] = 1
        elif action[1] == 'd':
            delta_state[2] = -1
        elif action[1] == 'c':
            delta_state[2] = 0

        return delta_state

    def _satisfy_starting_conditions(self):
        """
        Waits until the initial system conditions are satisfied before starting the main loop.
        """
        super(RiskAwareAgent, self)._satisfy_starting_conditions()

    def decide_next_target_state(self):
        abs_state_sys = self.abs_model.init_abs_state
        abs_state_sys_index = self.abs_model.get_state_index(abs_state_sys)
        prod_state_index, self.prod_state  = self.prod_auto.update_prod_state(abs_state_sys_index, self.prod_state)

        decision_index = self.optimal_policy[prod_state_index]
        sys_decision = self.abs_model.action_set[int(decision_index)]
        delta_state = self.action_to_state_transition(sys_decision)
        self.target_abs_state_sys = abs_state_sys + delta_state
        target_ref = self.cal_target_ref(self.target_abs_state_sys) 
        self.first_decision_made = True
        return target_ref
    
    def _decide(self, observation):
        """
        Calculates the action for the agent based on the risk aware algorithm.

        Parameters:
            observation (dict): Current state observation.

        Returns:
            tuple: A tuple containing the action (speed, steering_angle) and additional info.
        """
        # Update the current abstract ego state
        pos_x = max((observation['self_pos_x'] * PRESCAN_POS_SCALE), 0)  # use max() here due to the small deviation of the Prescan data
        pos_y = observation['self_pos_y'] * PRESCAN_POS_SCALE
        yaw = observation['self_yaw']           
        velocity = observation["self_vel"]   
        self.ego_state = np.array([pos_x, pos_y, yaw, velocity])
        with np.printoptions(precision=2, suppress=True):
            print(f"current car velocity: ", self.ego_state[3])
        self.abs_model.update_abs_init_state(self.ego_state)

        control_inputs = [0, 0]
        if self.policy_ready:
            # Decide the next target state
            if ((not self.first_decision_made) or   # The first decision of the policy is not made
                (np.array_equal(self.abs_model.init_abs_state, self.target_abs_state_sys))):    # The ego vehicle finished the last action
                self.target_state_sys = self.decide_next_target_state()

            # Compute control inputs
            a, steering_angle = self.mpc_con.solve(self.ego_state, self.target_state_sys)   # [acceleration, steering_angle]
            speed = velocity + a * self.agent_update_period

            control_inputs = [speed, -steering_angle]

        return control_inputs, None
