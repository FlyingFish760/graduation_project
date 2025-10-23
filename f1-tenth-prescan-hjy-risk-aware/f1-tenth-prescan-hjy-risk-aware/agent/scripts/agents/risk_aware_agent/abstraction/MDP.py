import networkx as nx


class MDP:
    def __init__(self, states, actions, transitions, labels_map, initial_state):
        """
        states: Set of all states
        actions: Set of all actions
        transitions: Dictionary mapping (state, action) to a array of probability with sum 1
        labels: Dictionary mapping each state to a label
        initial_state: The initial state of the MDP
        """
        self.states = states
        self.actions = actions
        self.transitions = transitions
        self.labelling = labels_map
        self.initial_state = initial_state

    def get_trans_prob(self, state, action):
        return self.transitions.get((state, action))

    # def structure_plot(self):
    #     G = nx.DiGraph() #Todo
