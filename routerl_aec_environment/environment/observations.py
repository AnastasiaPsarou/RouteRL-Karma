"""
Observation functions for RL agents (AVs).
"""

from gymnasium.spaces import Box
import numpy as np
from abc import ABC, abstractmethod
import os
import pandas as pd
from typing import List, Dict, Any, Union

from routerl_aec_environment.keychain import Keychain as kc
from .simulator import SumoSimulator


class Observations(ABC):
    """Abstract base class for observation functions.

    Args:
        machine_agents_list (List[Any]): List of machine agents.
        human_agents_list (List[Any]): List of human agents.
    """

    def __init__(self, machine_agents_list: List[Any], human_agents_list: List[Any]) -> None:
        self.machine_agents_list = machine_agents_list
        self.human_agents_list = human_agents_list

    @abstractmethod
    def __call__(self, all_agents: List[Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def observation_space(self) -> Dict[str, Box]:
        """Define the observation space for the observation function.

        Returns:
            Dict[str, Box]: A dictionary where keys are agent IDs and values are Gym spaces.
        """

        pass


class PreviousAgentStart(Observations):
    """Observes the number of agents with the same origin-destination and start time within a threshold.

    Args:
        machine_agents_list (List[Any]): List of machine agents.
        human_agents_list (List[Any]): List of human agents.
        simulation_params (Dict[str, Any]): Simulation parameters.
        agent_params (Dict[str, Any]): Agent parameters.
    Attributes:
        observations (List[Any]): List of observations.
    """

    def __init__(
        self,
        machine_agents_list: List[Any],
        human_agents_list: List[Any],
        simulation_params: Dict[str, Any],
        agent_params: Dict[str, Any],
        ) -> None:

        super().__init__(machine_agents_list, human_agents_list)
        self.simulation_params = simulation_params
        self.agent_params = agent_params
        self.observations = self.reset_observation()

    def __call__(self, all_agents: List[Any]) -> Dict[str, Any]:
        for machine in self.machine_agents_list:
            observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=int)

            for agent in all_agents:
                if (machine.id != agent.id and
                    machine.origin == agent.origin and
                    machine.destination == agent.destination and
                    abs(machine.start_time - agent.start_time) < machine.observed_span):
                    
                    observation[agent.last_action] += 1

            self.observations[str(machine.id)] = observation.tolist()

        return self.observations

    def reset_observation(self) -> Dict[str, np.ndarray]:
        """Reset observations to the initial state.

        Returns:
            Dict[str, np.ndarray]: A dictionary of initial observations for all machine agents.
        """

        return {
            str(agent.id): np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.float32)
            for agent in self.machine_agents_list
        }

    def observation_space(self) -> Dict[str, Box]:
        """Define the observation space for each machine agent.

        Returns:
            Dict[str, Box]: A dictionary where keys are agent IDs and values are Gym spaces.
        """

        return {
            str(agent.id): Box(
                low=0,
                high=len(self.human_agents_list) + len(self.machine_agents_list),
                shape=(self.simulation_params[kc.NUMBER_OF_PATHS],),
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }

    def agent_observations(self, agent_id: str, all_agents: List[Any]) -> np.ndarray:
        """Retrieve the observation for a specific agent.

        Args:
            agent_id (str): The ID of the agent.
        Returns:
            np.ndarray: The observation array for the specified agent.
        """
        for machine in self.machine_agents_list:
            if machine.id == int(agent_id):
                break
            
        observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)

        for agent in all_agents:
            if (machine.id != agent.id and
                machine.origin == agent.origin and
                machine.destination == agent.destination and
                machine.start_time > agent.start_time):
                
                observation[agent.last_action] += 1
        
        return observation


class PreviousAgentStartPlusStartTime(Observations):
    """Observes the number of agents with the same origin-destination and start time within a threshold
    and includes the start of the specific agent as well.
    """

    def __init__(
        self,
        machine_agents_list: List[Any],
        human_agents_list: List[Any],
        simulation_params: Dict[str, Any],
        agent_params: Dict[str, Any],
        observations_time_window: int
    ) -> None:
        """Initialize the observation function.

        Args:
            machine_agents_list (List[Any]): List of machine agents.
            human_agents_list (List[Any]): List of human agents.
            simulation_params (Dict[str, Any]): Dictionary of simulation parameters.
            agent_params (Dict[str, Any]): Dictionary of agent parameters.
        Returns:
            None
        """

        super().__init__(machine_agents_list, human_agents_list)
        self.simulation_params = simulation_params
        self.agent_params = agent_params
        self.observations = self.reset_observation()
        self.agent_vectors = {}
        self.time_window = observations_time_window

    def __call__(self, all_agents: List[Any]) -> Dict[str, Any]:
        """Generate observations for all agents.

        Args:
            all_agents (List[Any]): List of all agents.
        Returns:
            Dict[str, Any]: A dictionary of observations keyed by agent IDs.
        """

        """for machine in self.machine_agents_list:
            observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)

            for agent in all_agents:
                if (machine.id != agent.id and
                    machine.origin == agent.origin and
                    machine.destination == agent.destination and
                    machine.start_time > agent.start_time):
                    
                    observation[agent.last_action] += 1

            self.observations[str(machine.id)] = np.concatenate(
                [
                    np.array([machine.start_time], dtype=np.int32),  # Start time as scalar
                    observation  # Vector of observations
                ]
            )"""

        return self.observations

    def reset_observation(self) -> Dict[str, np.ndarray]:
        """Reset observations to the initial state.

        Returns:
            obs (Dict[str, np.ndarray]): A dictionary of initial observations for all machine agents.
        """
        # Initialize agent vectors as zero arrays
        self.agent_vectors = {
            agent: np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)
            for agent in self.machine_agents_list
        }
        
        # Gather observations in a consistent format
        obs = {
            str(agent.id): np.concatenate(  # Combine start_time and vector into a single array
                [
                    #np.array([agent.start_time], dtype=np.int32),  # Start time as scalar
                    self.agent_vectors[agent],  # Vector as array
                    np.array([0], dtype=np.int32),  # Start time as scalar
                ]
            )
            for agent in self.machine_agents_list
        }

        self.observations = obs

        return obs

    def observation_space(self) -> Dict[str, Box]:
        """
        Define the observation space for each machine agent.

        Returns:
            Dict[str, Box]: A dictionary where keys are agent IDs and values are Gym spaces.
        """

        total_size = 3 + self.simulation_params[kc.NUMBER_OF_PATHS] # including urgency & start time

        return {
            str(agent.id): Box(
                low=0,
                high=np.inf,
                shape=(total_size,),  # Combined size for start_time and vector
                dtype=np.int32
            )
            for agent in self.machine_agents_list
        }
    
    def agent_observations(self, agent_id: str, all_agents: List[Any]) -> np.ndarray:
        """Retrieve the observation for a specific agent.

        Args:
            agent_id (str): The ID of the agent.
        Returns:
            np.ndarray: The observation array for the specified agent.
        """
        for machine in self.machine_agents_list:
            if machine.id == int(agent_id):
                break
        
        # If the agent has already acted, return the observation that was previously calculated
        observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)

        for agent in all_agents:
            if (machine.id != agent.id and
                machine.origin == agent.origin and
                machine.destination == agent.destination and
                machine.start_time > agent.start_time):
                
                #dt = abs(agent.start_time - machine.start_time)
                #if 0 < dt < self.time_window:
                observation[agent.last_action] += 1

        # Normalize observations
        observation = observation / len(all_agents)
        #Normalize incomes over the highest agent's income        
        richest_agent = max(self.machine_agents_list, key=lambda a: a.income)

        observation = np.concatenate((observation, [machine.urgency], [machine.start_time/self.simulation_params[kc.SIMULATION_TIMESTEPS]], [machine.income/richest_agent.income]))
        #observation = np.concatenate(([machine.start_time], observation, [machine.urgency]))

        self.observations[str(machine.id)] = observation
        
        return observation
    


class PreviousAvgTTperRoute(Observations):
    """
    Observation function for monetary congestion pricing
    under fixed or variable traffic demand.
    """

    def __init__(
        self,
        machine_agents_list: List[Any],
        human_agents_list: List[Any],
        simulation_params: Dict[str, Any],
        agent_params: Dict[str, Any],
        observations_time_window: int,
        income_normalization_value: float,
        demand_levels=(200, 250, 300, 350, 400)
    ) -> None:

        self.simulation_params = simulation_params
        self.agent_params = agent_params
        self.time_window = observations_time_window
        self.income_normalization_value = income_normalization_value

        self.num_routes = self.simulation_params[
            kc.NUMBER_OF_PATHS
        ]

        # Fixed income normalization across commuting days
        self.income_normalization_value = float(
            income_normalization_value
        )

        if self.income_normalization_value <= 0:
            raise ValueError(
                "Income normalization value must be positive."
            )

        # Urgency-generation mechanisms
        self.urgency_types = (
            "independent",
            "temporal",
            "correlated"
        )

        # Traffic demand levels
        self.demand_levels = tuple(demand_levels)

        # Observation dimensionality
        self.total_size = (
            self.num_routes          # Historical travel times
            + 1                      # Daily urgency
            + 1                      # Departure time
            + 1                      # Income
            + len(self.urgency_types) # Urgency mechanism
            + 2                      # Monetary route prices
            + len(self.demand_levels) # Traffic demand
        )

        super().__init__(
            machine_agents_list,
            human_agents_list
        )

        self.historic_travel_times = []

        self.observations = self.reset_observation()

    def __call__(
        self,
        all_agents: List[Any]
    ) -> Dict[str, Any]:

        return self.observations

    def reset_observation(self) -> Dict[str, np.ndarray]:
        """
        Initialize observations for all active machine agents.
        """

        self.agent_vectors = {
            agent: np.zeros(
                self.num_routes,
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }

        self.observations = {
            str(agent.id): np.zeros(
                self.total_size,
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }

        return self.observations

    def observation_space(self) -> Dict[str, Box]:
        """
        Define the observation space for every active agent.
        """

        return {
            str(agent.id): Box(
                low=0.0,
                high=np.inf,
                shape=(self.total_size,),
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }

    def agent_observations(
        self,
        agent_id: str,
        all_agents: List[Any],
        historic_data,
        price_route_0: float,
        price_route_1: float,
        demand_level: int
    ) -> np.ndarray:
        """
        Generate an individual commuter's observation.
        """

        # Identify the corresponding machine agent
        machine = next(
            (
                machine
                for machine in self.machine_agents_list
                if machine.id == int(agent_id)
            ),
            None
        )

        if machine is None:
            raise ValueError(
                f"Unknown active machine agent: {agent_id}"
            )

        # ----------------------------------------------------
        # 1. Historical travel times
        # ----------------------------------------------------

        actions = tuple(range(self.num_routes))

        if historic_data:

            mean_tt_before = (
                self.historic_means_before_for_agent_all_episodes(
                    agent_id=machine.id,
                    historic_data=historic_data,
                    actions=actions,
                    k_closest_before=self.time_window
                )
            )

            mean_tt_before = np.array(
                [
                    mean_tt_before[action]
                    for action in actions
                ],
                dtype=np.float32
            ) / 100.0

        else:

            mean_tt_before = np.zeros(
                self.num_routes,
                dtype=np.float32
            )

        # Replace missing historical travel times with zero
        mean_tt_before = np.nan_to_num(
            mean_tt_before,
            nan=0.0
        )

        # ----------------------------------------------------
        # 2. Individual daily urgency
        # ----------------------------------------------------

        urgency = np.array(
            [machine.urgency],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # 3. Normalized departure time
        # ----------------------------------------------------

        departure_time = np.array(
            [
                machine.start_time
                / self.simulation_params[
                    kc.SIMULATION_TIMESTEPS
                ]
            ],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # 4. Normalized income
        # ----------------------------------------------------

        income = np.array(
            [
                machine.income
                / self.income_normalization_value
            ],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # 5. One-hot encoded urgency-generation mechanism
        # ----------------------------------------------------

        urgency_type = getattr(
            machine,
            "urgency_type",
            None
        )

        if urgency_type not in self.urgency_types:
            raise ValueError(
                f"Unknown urgency type: {urgency_type}. "
                f"Agent: {agent_id}"
            )

        urgency_type_one_hot = np.zeros(
            len(self.urgency_types),
            dtype=np.float32
        )

        urgency_type_index = self.urgency_types.index(
            urgency_type
        )

        urgency_type_one_hot[
            urgency_type_index
        ] = 1.0

        # ----------------------------------------------------
        # 6. Current monetary route prices
        # ----------------------------------------------------

        route_prices = np.array(
            [
                price_route_0,
                price_route_1
            ],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # 7. One-hot encoded traffic demand
        # ----------------------------------------------------

        if demand_level not in self.demand_levels:
            raise ValueError(
                f"Unknown demand level: {demand_level}"
            )

        demand_one_hot = np.zeros(
            len(self.demand_levels),
            dtype=np.float32
        )

        demand_index = self.demand_levels.index(
            demand_level
        )

        demand_one_hot[demand_index] = 1.0

        # ----------------------------------------------------
        # Construct the complete observation
        # ----------------------------------------------------

        observation = np.concatenate(
            (
                mean_tt_before,
                urgency,
                departure_time,
                income,
                urgency_type_one_hot,
                route_prices,
                demand_one_hot
            )
        ).astype(np.float32)

        # Validate observation dimensionality
        if observation.shape != (self.total_size,):

            raise ValueError(
                f"Unexpected observation shape: "
                f"{observation.shape}. "
                f"Expected: ({self.total_size},)"
            )

        if not np.all(np.isfinite(observation)):

            raise ValueError(
                f"Non-finite observation for agent {agent_id}"
            )

        self.observations[str(machine.id)] = observation

        return observation

    def historic_means_before_for_agent_all_episodes(
        self,
        agent_id: int,
        historic_data,
        actions=(0, 1, 2),
        time_key="start_time",
        action_key="action",
        tt_key="travel_time",
        id_key="id",
        fill_value=np.nan,
        k_closest_before=20,
    ):
        """
        Calculate historical average travel times across
        routes using the closest earlier departures from
        previous commuting days.
        """

        if not historic_data:

            return {
                action: fill_value
                for action in actions
            }

        # Support a single commuting day as input
        if (
            isinstance(historic_data, list)
            and historic_data
            and isinstance(historic_data[0], dict)
        ):

            historic_data = [historic_data]

        total_sum_tt = {
            action: 0.0
            for action in actions
        }

        total_cnt_tt = {
            action: 0
            for action in actions
        }

        for records in historic_data:

            if not records:
                continue

            # Find this commuter's historical trip
            agent_recs = [
                record
                for record in records
                if (
                    isinstance(record, dict)
                    and record.get(id_key) == agent_id
                )
            ]

            # Under variable demand, the commuter
            # may not have participated on this day.
            if not agent_recs:
                continue

            def safe_time(record):

                t = record.get(time_key)

                try:

                    value = float(t)

                    if np.isfinite(value):
                        return value

                    return np.inf

                except (TypeError, ValueError):

                    return np.inf

            agent_rec = min(
                agent_recs,
                key=safe_time
            )

            agent_t = safe_time(agent_rec)

            if not np.isfinite(agent_t):
                continue

            # Collect valid earlier departures
            earlier = []

            for record in records:

                if not isinstance(record, dict):
                    continue

                t = record.get(time_key)
                action = record.get(action_key)
                tt = record.get(tt_key)
                rid = record.get(id_key)

                if (
                    t is None
                    or tt is None
                    or rid is None
                ):
                    continue

                try:

                    t = float(t)
                    tt = float(tt)

                except (TypeError, ValueError):

                    continue

                if (
                    not np.isfinite(t)
                    or not np.isfinite(tt)
                ):
                    continue

                if t < agent_t and action in actions:

                    earlier.append(
                        (t, action, tt, rid)
                    )

            # Select the closest earlier departures
            if k_closest_before is not None:

                earlier.sort(
                    key=lambda x: x[0],
                    reverse=True
                )

                earlier = earlier[:k_closest_before]

            # Accumulate route-specific travel times
            for t, action, tt, rid in earlier:

                total_sum_tt[action] += tt
                total_cnt_tt[action] += 1

        # Calculate pooled historical travel times
        overall_mean_tt_before = {
            action: (
                total_sum_tt[action]
                / total_cnt_tt[action]
                if total_cnt_tt[action] > 0
                else fill_value
            )
            for action in actions
        }

        return overall_mean_tt_before
    

class PreviousAgentStartPlusStartTimeDetectorData(Observations):
    """Observes the number of agents with the same origin-destination and start time within a threshold
    and includes the start of the specific agent as well.
    """

    def __init__(
        self,
        machine_agents_list: List[Any],
        human_agents_list: List[Any],
        simulation_params: Dict[str, Any],
        plotter_params: Dict[str, Any],
        agent_params: Dict[str, Any],
        simulator: SumoSimulator
    ) -> None:
        """Initialize the observation function.

        Args:
            machine_agents_list (List[Any]): List of machine agents.
            human_agents_list (List[Any]): List of human agents.
            simulation_params (Dict[str, Any]): Dictionary of simulation parameters.
            agent_params (Dict[str, Any]): Dictionary of agent parameters.
        Returns:
            None
        """

        super().__init__(machine_agents_list, human_agents_list)
        self.simulation_params = simulation_params
        self.agent_params = agent_params
        self.plotter_params = plotter_params
        self.observations = self.reset_observation()
        self.agent_vectors = {}
        self.simulator = simulator

    def __call__(self, all_agents: List[Any]) -> Dict[str, Any]:
        """Generate observations for all agents.

        Args:
            all_agents (List[Any]): List of all agents.
        Returns:
            Dict[str, Any]: A dictionary of observations keyed by agent IDs.
        """

        return self.observations

    def reset_observation(self) -> Dict[str, np.ndarray]:
        """Reset observations to the initial state.

        Returns:
            obs (Dict[str, np.ndarray]): A dictionary of initial observations for all machine agents.
        """
        # Initialize agent vectors as zero arrays
        self.agent_vectors = {
            agent: np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)
            for agent in self.machine_agents_list
        }
        
        # Gather observations in a consistent format
        obs = {
            str(agent.id): np.concatenate(  # Combine start_time and vector into a single array
                [
                    np.array([agent.start_time], dtype=np.int32),  # Start time as scalar
                    self.agent_vectors[agent],  # Vector as array
                    np.array([0, 0], dtype=np.int32) # Detectors data is zero
                ]
            )
            for agent in self.machine_agents_list
        }

        self.observations = obs

        return obs

    def observation_space(self) -> Dict[str, Box]:
        """
        Define the observation space for each machine agent.

        Returns:
            Dict[str, Box]: A dictionary where keys are agent IDs and values are Gym spaces.
        """

        total_size = 1 + self.simulation_params[kc.NUMBER_OF_PATHS] + 2 # 2 detectors data are used here

        return {
            str(agent.id): Box(
                low=0,
                high=np.inf,
                shape=(total_size,),  # Combined size for start_time and vector
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }
    
    def agent_observations(self, agent_id: str, all_agents: List[Any]) -> np.ndarray:
        """Retrieve the observation for a specific agent.

        Args:
            agent_id (str): The ID of the agent.
        Returns:
            np.ndarray: The observation array for the specified agent.
        """
        for machine in self.machine_agents_list:
            if machine.id == int(agent_id):
                break
            
        observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)

        file_path = f"{self.plotter_params[kc.RECORDS_FOLDER] + '/' + kc.DETECTOR_STOPPED_VEHICLES}/stopped_vehicles{self.simulator.timestep}.csv"

        # If the file doesn't exist, fallback to previous timestep
        if not os.path.isfile(file_path):
            file_path = f"{self.plotter_params[kc.RECORDS_FOLDER] + '/' + kc.DETECTOR_STOPPED_VEHICLES}/stopped_vehicles{self.simulator.timestep - 1}.csv"

        df = pd.read_csv(file_path)

        # Filter and count vehicles per detector
        # In the TRY network I am interested on the detectors E1 and E7
        e7_count = df[df["detector"] == "E7_det"]["vehicle_id"].nunique()
        e1_count = df[df["detector"] == "E1_det"]["vehicle_id"].nunique()

        detector_data_array = np.array([e7_count, e1_count])

        # Calculate the decisions of the vehicles that have start time smaller than the start time of the specific agent.
        for agent in all_agents:
            if (machine.id != agent.id and
                machine.origin == agent.origin and
                machine.destination == agent.destination and
                machine.start_time > agent.start_time):
                
                observation[agent.last_action] += 1

        observation = np.concatenate(([machine.start_time], observation, detector_data_array))

        self.observations[str(machine.id)] = observation

        return observation



################ Under work below ################
##################################################

class PreviousAgentStartPlusStartTimeMarginalCost(Observations):
    """Observes the number of agents with the same origin-destination and start time within a threshold
    and includes the start of the specific agent as well.
    """

    def __init__(
        self,
        machine_agents_list: List[Any],
        human_agents_list: List[Any],
        simulation_params: Dict[str, Any],
        agent_params: Dict[str, Any],
    ) -> None:
        """Initialize the observation function.

        Args:
            machine_agents_list (List[Any]): List of machine agents.
            human_agents_list (List[Any]): List of human agents.
            simulation_params (Dict[str, Any]): Dictionary of simulation parameters.
            agent_params (Dict[str, Any]): Dictionary of agent parameters.
        Returns:
            None
        """

        super().__init__(machine_agents_list, human_agents_list)
        self.simulation_params = simulation_params
        self.agent_params = agent_params
        self.observations = self.reset_observation()
        self.agent_vectors = {}

    def __call__(self, all_agents: List[Any]) -> Dict[str, Any]:
        """Generate observations for all agents.

        Args:
            all_agents (List[Any]): List of all agents.
        Returns:
            Dict[str, Any]: A dictionary of observations keyed by agent IDs.
        """
        return self.observations

    def reset_observation(self) -> Dict[str, np.ndarray]:
        """Reset observations to the initial state.

        Returns:
            obs (Dict[str, np.ndarray]): A dictionary of initial observations for all machine agents.
        """

        # Initialize agent vectors as zero arrays
        self.agent_vectors = {
            agent: np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)
            for agent in self.machine_agents_list
        }
        
        # Gather observations in a consistent format
        obs = {
            str(agent.id): np.concatenate(  # Combine start_time and vector into a single array
                [
                    np.array([agent.start_time], dtype=np.int32),  # Start time as scalar
                    self.agent_vectors[agent]  # Vector as array
                ]
            )
            for agent in self.machine_agents_list
        }

        self.observations = obs

        return obs
    
    def compute_marginal_cost(self, agent_id, all_agents, travel_times_list):
        from .environment import TrafficEnvironment ## added here because there was circular import problem

        #print(all_agents, "\n\n\n", all_agents[0].start_time, "\n\n\n")
        #print("I am agent ", agent_id, "\n\n\n")

        
        """for agent in all_agents:
            print("all_agents are: ", agent, "\n\n\n")
        print("Travel time list is: ", travel_times_list, "\n\n\n")"""

        for machine in self.machine_agents_list:
            if machine.id == int(agent_id):
                break
        
        agents_to_calculate_marginal_cost = []

        for agent in all_agents:
            if agent.kind == kc.TYPE_MACHINE and agent.start_time < machine.start_time:
                agents_to_calculate_marginal_cost.append(agent)

        print("agents to calculate marginal cost", agents_to_calculate_marginal_cost, "\n\n\n")
        
        ## Delete each agent from the environment
        for machine_agent in agents_to_calculate_marginal_cost:
            df = pd.read_csv(os.path.join(self.agent_params[kc.RECORDS_FOLDER], self.agent_params[kc.AGENTS_CSV_FILE_NAME]))

            df["id"] = df["id"].astype(int)
            df = df[df["id"] != int(machine_agent.id)]

            df.to_csv(os.path.join(self.agent_params[kc.RECORDS_FOLDER], "agents2.csv"), index=False)

            actions = []
            for index, row in df.iterrows():
                for agent in all_agents: ## all_agents doesn't have the correct actions of the agents
                    #if agent.start_time < machine.start_time and row['id'] == agent.id:
                    if row['id'] == agent.id:
                        #print("Append action ", agent.last_action, "for agent", agent.id)
                        actions.append(agent.last_action)
                    
            print("actions are: ", actions, "\n\n\n")

            env_params = {
                "agent_parameters" : {
                    "new_machines_after_mutation": 10,
                    "agents_csv_file_name": "agents2.csv",

                    "human_parameters" :
                    {
                        "model" : "general_model",

                        "noise_weight_agent" : 0,
                        "noise_weight_path" : 0.8,
                        "noise_weight_day" : 0.2,

                        "beta" : -1,
                        "beta_k_i_variability" : 0.1,
                        "epsilon_i_variability" : 0.1,
                        "epsilon_k_i_variability" : 0.1,
                        "epsilon_k_i_t_variability" : 0.1,

                        "greedy" : 0.9,
                        "gamma_c" : 0.0,
                        "gamma_u" : 0.0,
                        "remember" : 1,

                        "alpha_zero" : 0.8,
                        "alphas" : [0.2]  
                    },
                    "machine_parameters" :
                    {
                        "behavior" : "cooperative",
                        "observation_type" : "previous_agents_plus_start_time_marginal_cost",
                    }
                },
                "simulator_parameters" : {
                    "network_name" : "two_route_yield",
                    "sumo_type" : "sumo-gui",
                },  
                "plotter_parameters" : {
                    "smooth_by" : 50,
                    "phase_names" : [
                        "Human learning", 
                        "Mutation - Machine learning",
                        "Testing phase"
                    ]
                },
                "path_generation_parameters":
                {
                    "number_of_paths" : 4,
                    "beta" : -.5,
                    "visualize_paths" : True
                }
            }

            env = TrafficEnvironment(seed=42, create_agents=False, create_paths=True, marginal_cost=True, **env_params)
            env.start(use_subprocess=True)

            for agent, action in zip(env.all_agents, actions):
                agent.default_action = action
                print("agent action that was just used: ", action, agent.kind)
            print("Step inside observations\n\n")
            env.step()

            original_travel_times = {entry['id']: entry for entry in travel_times_list}
            simulated_travel_times = {entry['id']: entry for entry in env.travel_times_list}

            """for entry in travel_times_list:
                if entry['id'] == agent_id:
                    return entry['travel_time']"""
            ## Does not take the correct action
            print("\nafter one step\n", env.travel_times_list, "\n\n\n")
            print("Initial travel_time_list is: ", travel_times_list, "\n\n\n")
            #print("after env.step\n")"""   

            ##

            env.stop_simulation() 
            print("Simulation is over\n\n")

        return 

    def observation_space(self) -> Dict[str, Box]:
        """
        Define the observation space for each machine agent.

        Returns:
            Dict[str, Box]: A dictionary where keys are agent IDs and values are Gym spaces.
        """

        total_size = 1 + self.simulation_params[kc.NUMBER_OF_PATHS]

        return {
            str(agent.id): Box(
                low=0,
                high=np.inf,
                shape=(total_size,),  # Combined size for start_time and vector
                dtype=np.float32
            )
            for agent in self.machine_agents_list
        }
    
    def agent_observations(self, agent_id: str, all_agents: List[Any], travel_times_list: List[Any]) -> np.ndarray:
        """Retrieve the observation for a specific agent.

        Args:
            agent_id (str): The ID of the agent.
        Returns:
            np.ndarray: The observation array for the specified agent.
        """
        self.compute_marginal_cost(agent_id, all_agents, travel_times_list)

        for machine in self.machine_agents_list:
            if machine.id == int(agent_id):
                break

        
        observation = np.zeros(self.simulation_params[kc.NUMBER_OF_PATHS], dtype=np.int32)

        for agent in all_agents:
            if (machine.id != agent.id and
                machine.origin == agent.origin and
                machine.destination == agent.destination and
                machine.start_time > agent.start_time):
                
                observation[agent.last_action] += 1

        observation = np.concatenate(([machine.start_time], observation))

        self.observations[str(machine.id)] = observation
        
        return observation
    