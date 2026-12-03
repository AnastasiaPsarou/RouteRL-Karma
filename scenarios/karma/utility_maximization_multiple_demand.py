import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import random
import sys
from copy import deepcopy

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from routerl_aec_environment_karma import TrafficEnvironment, GeneralBiddingModel


# ============================================================
# CONFIGURATION
# ============================================================
DEFAULT_SEED = 9
DEMAND_MODE = "variable"  # "variable" or "fixed"
DEMAND_LEVELS = [200, 250, 300, 350, 400]
FIXED_DEMAND = 300

TRAINING_EPISODES = 44
TESTING_EPISODES = 0
NUMBER_OF_DAYS = 30
BID_EXPLORATION = 0.2

# Keep the original value. The actual action space is checked against
# the current prices; increase only if needed and match the MARL setup.
MAX_ALLOWED_BID = 5
FIXED_ROUTE_PRICES = (7, 2, 0)

# Use the common price combination as a fixed utility prior for all commuters.
# This does not change the actual auction prices or reset learned utilities.
PRIOR_ROUTE_PRICES = (6, 3, 0)

# False preserves the original reward * urgency learning update.
# Set True if completed_day_rewards already contains urgency weighting.
REWARDS_ALREADY_URGENCY_WEIGHTED = False

FREE_FLOW_TIMES = np.array([
    1.6909107271418287,
    3.132800693054684,
    5.046186396270061,
])

ORIGINS = ["E0"]
DESTINATIONS = ["E17.600"]
OUTPUT_ROOT = "/scratch/tmp/psarou_karma_part_c"
CUSTOM_NETWORK_FOLDER = "../../network_analysis/network_base"


# ============================================================
# CURRENT ROUTE PRICES AND INITIAL UTILITY PRIOR
# ============================================================
def get_daily_route_prices(env):
    """Read the live auction prices, not the fixed-demand defaults.

    Read the current_price_route_* attributes used by stackelberg_auction().
    Route 2 is the free fallback route in the original experiment.
    """
    try:
        raw = (
            env.current_price_route_0,
            env.current_price_route_1,
            0,
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Cannot read live Karma prices. Adapt get_daily_route_prices() "
            "to the price attributes used by your Karma environment."
        ) from exc

    prices = np.asarray(raw, dtype=float)
    if (prices.shape != (3,) or not np.all(np.isfinite(prices))
            or np.any(prices < 0) or np.any(prices != np.floor(prices))):
        raise ValueError(f"Invalid Karma prices: {raw}")
    return tuple(int(p) for p in prices)


def make_option_prior_fn(prices):
    """Preserve the original free-flow-based utility initialization.

    Freeze the reference prices for initialization, including if the model
    evaluates this callback lazily. Do not overwrite any learned utility.
    """
    p0, p1, _ = prices

    def initialize_bid_utility(option, base_costs):
        if option[0] >= p0:
            return 0.1 * base_costs[0]
        elif option[1] >= p1:
            return 0.1 * base_costs[1]
        else:
            return 0.1 * base_costs[2]

    return initialize_bid_utility


def initialize_utility_models(env, machine_by_id):
    prior_prices = PRIOR_ROUTE_PRICES
    print("Initial utility prior prices:", prior_prices)

    for machine in machine_by_id.values():
        model_params = {
            **env.params["agent_parameters"]["human_parameters"],
            "option_prior_fn": make_option_prior_fn(prior_prices),
        }
        machine.utility = GeneralBiddingModel(
            model_params, FREE_FLOW_TIMES.copy()
        )
        machine.utility.bid_exploration = BID_EXPLORATION


def check_action_space(env, agent, prices):
    """Check actual bid bounds rather than guessing what max_allowed_bid means."""
    space = env._action_spaces[agent]
    if not hasattr(space, "nvec"):
        raise RuntimeError("Expected the original MultiDiscrete Karma bid space.")
    nvec = np.asarray(space.nvec, dtype=int)
    if nvec.shape != (3,) or np.any(nvec <= 0):
        raise RuntimeError(f"Unexpected Karma bid space: {nvec}")
    if np.any(np.asarray(prices) >= nvec):
        raise RuntimeError(
            f"Daily prices {prices} exceed the available bid bounds "
            f"{(nvec - 1).tolist()}. Check MAX_ALLOWED_BID and the "
            "GeneralBiddingModel bid alternatives against the MARL setup."
        )
    return nvec


# ============================================================
# COMPLETED-DAY OUTCOMES
# ============================================================
def get_completed_day_outcomes(env, previous_day, demand, experiences):
    """Retrieve results of the day that just finished, not the next day."""
    if env.day != previous_day + 1:
        raise RuntimeError("Expected exactly one completed commuting day.")

    required = (
        "completed_day_index",
        "completed_day_demand",
        "completed_day_rewards",
    )
    missing = [key for key in required if not hasattr(env, key)]
    if missing:
        raise RuntimeError(
            f"Missing completed-day reward snapshots: {missing}."
        )
    if env.completed_day_index != env.day:
        raise RuntimeError("Completed-day snapshot index does not match env.day.")
    if env.completed_day_demand != demand:
        raise RuntimeError("Completed-day demand does not match the rollout day.")

    rewards = {str(k): float(v) for k, v in env.completed_day_rewards.items()}
    ids = set(experiences)

    # The permanent pool retains commuters even when they are not selected
    # for the next day. Read only the routes of today's actual bidders.
    routes = {}
    for machine in env.agent_pool:
        name = str(machine.id)
        if name not in ids:
            continue
        route = getattr(machine, "route", None)
        if route is None or route not in (0, 1, 2):
            raise RuntimeError(f"Missing or invalid assigned route for agent {name}: {route}")
        routes[name] = int(route)
    if len(ids) != demand or set(rewards) != ids or set(routes) != ids:
        raise RuntimeError(
            f"Completed-day IDs do not match: demand={demand}, "
            f"actions={len(ids)}, rewards={len(rewards)}, routes={len(routes)}."
        )
    if not all(np.isfinite(r) for r in rewards.values()):
        raise RuntimeError("Non-finite completed-day reward.")
    return rewards, routes


# ============================================================
# RUN ONE EPISODE
# ============================================================
def run_episode(env, machine_by_id, episode, training, price_by_demand,
                initialize_models=False):
    env.reset()
    experiences = {}
    completed_days = 0
    daily_demand = None
    daily_prices = None
    day_index = None

    # Initialize only once, after the first actual rollout reset.
    # All permanent commuters receive the same reference price convention.
    if initialize_models:
        initialize_utility_models(env, machine_by_id)
        if not training:
            for machine in machine_by_id.values():
                machine.utility.bid_exploration = 0.0

    # Check that reset did not replace the persistent commuter objects.
    if {str(m.id) for m in env.agent_pool} != set(machine_by_id):
        raise RuntimeError("The permanent population changed during reset.")
    if any(machine_by_id[str(m.id)] is not m for m in env.agent_pool):
        raise RuntimeError("Reset replaced commuter objects; utility models must persist.")

    for agent in env.agent_iter():
        observation, _, termination, truncation, _ = env.last()

        if termination or truncation:
            env.step(None)
            continue

        agent_id = str(agent)
        machine = machine_by_id[agent_id]
        day_before_step = env.day

        if not experiences:
            day_index = day_before_step
            daily_demand = int(env.current_demand_level)
            allowed_demands = DEMAND_LEVELS if DEMAND_MODE == "variable" else [FIXED_DEMAND]
            if daily_demand not in allowed_demands:
                raise RuntimeError(f"Unexpected daily demand: {daily_demand}")
            daily_prices = get_daily_route_prices(env)
            check_action_space(env, agent, daily_prices)

            # The city uses a predetermined price combination for each demand.
            previous_prices = price_by_demand.setdefault(daily_demand, daily_prices)
            if previous_prices != daily_prices:
                raise RuntimeError(
                    f"Prices changed for demand {daily_demand}: "
                    f"{previous_prices} -> {daily_prices}."
                )
        elif day_before_step != day_index:
            raise RuntimeError("Day changed before its outcomes were processed.")

        if agent_id in experiences:
            raise RuntimeError(f"Agent {agent_id} acted twice on day {env.day}.")

        # Keep the original utility-maximizing decision rule.
        saved_observation = deepcopy(observation)
        urgency = float(machine.urgency)

        utility_state = dict(observation)
        utility_state["karma_balance"] = float(machine.karma_balance)

        action = machine.utility.act(utility_state)
        
        machine.action = action
        machine.observation = observation

        # Only real trips generate learning experiences.
        experiences[agent_id] = {
            "observation": saved_observation,
            "action": deepcopy(action),
            "urgency": urgency,
        }

        env.step(action)

        # The final bid triggers the daily simulation and day transition.
        if env.day != day_before_step:
            rewards, routes = get_completed_day_outcomes(
                env, day_before_step, daily_demand, experiences
            )

            if training:
                for name, experience in experiences.items():
                    learning_reward = rewards[name]
                    if not REWARDS_ALREADY_URGENCY_WEIGHTED:
                        learning_reward *= experience["urgency"]

                    machine_by_id[name].utility.learn(
                        experience["observation"],
                        experience["action"],
                        learning_reward,
                        chosen_route=routes[name],
                    )

            completed_days += 1
            phase = "TRAIN" if training else "TEST"
            tqdm.write(
                f"[{phase} {episode + 1}] Day {completed_days:02d}: "
                f"demand={daily_demand}, prices={daily_prices}, "
                f"trips={len(experiences)}, "
                f"utility_updates={len(experiences) if training else 0}"
            )
            experiences.clear()

    if experiences or completed_days != NUMBER_OF_DAYS:
        raise RuntimeError(
            f"Episode ended with {completed_days}/{NUMBER_OF_DAYS} completed "
            f"days and {len(experiences)} pending trips."
        )


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Utility-maximizing Karma bidders")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    args = parser.parse_args()
    seed = args.seed

    if DEMAND_MODE not in ("variable", "fixed"):
        raise ValueError("Invalid DEMAND_MODE.")
    if (not DEMAND_LEVELS or min(DEMAND_LEVELS) < 1 or FIXED_DEMAND < 1
            or len(set(DEMAND_LEVELS)) != len(DEMAND_LEVELS)
            or NUMBER_OF_DAYS < 1 or min(TRAINING_EPISODES, TESTING_EPISODES) < 0
            or TRAINING_EPISODES + TESTING_EPISODES < 1):
        raise ValueError("Invalid demand or episode configuration.")

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_agents = max(DEMAND_LEVELS) if DEMAND_MODE == "variable" else FIXED_DEMAND
    new_machines_after_mutation = num_agents
    total_episodes = TRAINING_EPISODES + TESTING_EPISODES
    tag = "variable_demand" if DEMAND_MODE == "variable" else f"{FIXED_DEMAND}_agents"

    records_folder = os.path.join(OUTPUT_ROOT, f"training_records_utility_{tag}_{seed}")
    plots_folder = os.path.join(OUTPUT_ROOT, f"plots_utility_{tag}_{seed}")

    env_params = {
        "agent_parameters": {
            "new_machines_after_mutation": new_machines_after_mutation,
            "num_agents": num_agents,
            "machine_parameters": {
                "behavior": "selfish",
                "observation_type": "previous_agents_avg_tt_per_route",
                "route_0_fee": 0,
                "travel_time_normalization_value": 16.5,
                "reward_w3": 0,
                "max_allowed_bid": MAX_ALLOWED_BID,
            },
        },
        "simulator_parameters": {
            "network_name": "network",
            "custom_network_folder": CUSTOM_NETWORK_FOLDER,
            "sumo_type": "sumo",
            "simulation_timesteps": 100,
        },
        "environment_parameters": {
            "observations_time_window": 10,
            "save_every": 1,
            "number_of_days": NUMBER_OF_DAYS,
            "demand_mode": DEMAND_MODE,
            "demand_levels": DEMAND_LEVELS if DEMAND_MODE == "variable" else [FIXED_DEMAND],
            # Fixed-mode prices. Variable mode must obtain the actual daily
            # price combination from the environment's demand configuration.
            "centrally_defined_price_route_0": FIXED_ROUTE_PRICES[0],
            "centrally_defined_price_route_1": FIXED_ROUTE_PRICES[1],
        },
        "plotter_parameters": {
            "phases": [1, total_episodes],
            "smooth_by": 50,
            "phase_names": ["Mutation and AV learning", "Testing phase"],
            "records_folder": records_folder,
            "plots_folder": plots_folder,
            "plot_choices": "basic",
        },
        "path_generation_parameters": {
            "origins": ORIGINS,
            "destinations": DESTINATIONS,
            "number_of_paths": 3,
            "beta": -1,
            "visualize_paths": True,
            "all_origins_to_all_destinations": False,
        },
    }

    env = TrafficEnvironment(
        seed=seed, create_agents=True, create_paths=True,
        karma_pricing=True, **env_params
    )

    # Preserve the urgency-generation setup of the supplied script.
    env.testing_urgency_function()

    print("Number of total agents:", len(env.all_agents))
    print("Number of human agents:", len(env.human_agents))
    print("Number of machine agents:", len(env.machine_agents))

    env.start()
    try:
        # Follow the variable-demand environment's initialization sequence:
        # mutation converts the full permanent population; reset starts rollout.
        env.mutation(mutation_start_percentile=0)
        machine_by_id = {str(machine.id): machine for machine in env.agent_pool}
        if len(machine_by_id) != num_agents:
            raise RuntimeError("Unexpected permanent population size or duplicate IDs.")

        print("Permanent population:", len(machine_by_id))
        print("Demand mode:", DEMAND_MODE)
        print("Demand levels:", DEMAND_LEVELS if DEMAND_MODE == "variable" else [FIXED_DEMAND])

        price_by_demand = {}
        models_initialized = False

        with tqdm(total=total_episodes, desc="Utility-maximizing bidders") as pbar:
            for episode in range(TRAINING_EPISODES):
                run_episode(env, machine_by_id, episode, training=True,
                            price_by_demand=price_by_demand,
                            initialize_models=not models_initialized)
                models_initialized = True
                pbar.update(1)

            # Freeze every model, including commuters absent on the last day.
            if models_initialized:
                for machine in machine_by_id.values():
                    machine.utility.bid_exploration = 0.0

            for episode in range(TESTING_EPISODES):
                run_episode(env, machine_by_id, episode, training=False,
                            price_by_demand=price_by_demand,
                            initialize_models=not models_initialized)
                models_initialized = True
                pbar.update(1)

        print("Observed prices by demand:", dict(sorted(price_by_demand.items())))
        env.plot_results()
    finally:
        env.stop_simulation()


if __name__ == "__main__":
    main()
