"""Myopic Karma threshold baseline with variable daily traffic demand.

Uses the variable-demand interface from the supplied MAPPO script, while
retaining the bidding behavior and simulation settings of the Karma baseline.
The Karma environment must itself support daily demand and price selection.
"""

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
)
from routerl_aec_environment_karma import TrafficEnvironment

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------------------------------------------
# Configuration: edit all experimental settings here
# ------------------------------------------------------------

# Experiment and daily demand
SEED = 10
DEMAND_MODE = "variable"
DEMAND_LEVELS = (200, 250, 300, 350, 400)
TRAINING_EPISODES = 200  # Warm-up / simulation only; no learning.
TESTING_EPISODES = 0
NUMBER_OF_DAYS = 30

# Myopic Karma bidding
ZERO_BID_PROBABILITY = 0.10
MAX_ALLOWED_BID = 5  # Original setting; actual nvec is checked below.
# Initial configuration only. The environment must supply the actual
# demand-specific Karma route prices for each commuting day.
INITIAL_ROUTE_PRICES = (7, 2, 0)

# Agent parameters
AGENT_BEHAVIOR = "selfish"
OBSERVATION_TYPE = "previous_agents_avg_tt_per_route"
ROUTE_0_FEE = 0
TRAVEL_TIME_NORMALIZATION_VALUE = 100
MUTATION_START_PERCENTILE = 0

# Simulation parameters
NETWORK_NAME = "network"
CUSTOM_NETWORK_FOLDER = "../../network_analysis/network_base"
SUMO_TYPE = "sumo"
SIMULATION_TIMESTEPS = 100

# Environment parameters
OBSERVATIONS_TIME_WINDOW = 10
SAVE_EVERY = 1
CREATE_AGENTS = True
CREATE_PATHS = True
KARMA_PRICING = True

# Path generation
ORIGINS = ["E0"]
DESTINATIONS = ["E17.600"]
NUMBER_OF_PATHS = 3  # The myopic bidding rule expects three routes.
BETA = -1
VISUALIZE_PATHS = True
ALL_ORIGINS_TO_ALL_DESTINATIONS = False

# Output and plotting
EXPERIMENT_TAG = "karma_rule_based_variable_{levels}_seed_{seed}"
RECORDS_FOLDER = "training_records_{tag}"
PLOTS_FOLDER = "plots_{tag}"
DAILY_LOG_PATH = "daily_demand_{tag}.csv"
SMOOTH_BY = 50
PHASE_NAMES = ["Rule-based bidding", "Testing"]
PLOT_CHOICES = "basic"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--demand_levels", type=int, nargs="+",
                        default=DEMAND_LEVELS)
    parser.add_argument("--training_episodes", type=int,
                        default=TRAINING_EPISODES)
    parser.add_argument("--testing_episodes", type=int,
                        default=TESTING_EPISODES)
    parser.add_argument("--number_of_days", type=int, default=NUMBER_OF_DAYS)
    parser.add_argument("--max_allowed_bid", type=int, default=MAX_ALLOWED_BID)
    args = parser.parse_args()
    if not 0 <= ZERO_BID_PROBABILITY <= 1:
        parser.error("ZERO_BID_PROBABILITY must be between 0 and 1.")
    if DEMAND_MODE != "variable" or NUMBER_OF_PATHS != 3 or INITIAL_ROUTE_PRICES[2] != 0:
        parser.error("This baseline requires variable demand, three routes and a free route 2.")
    if (min(args.demand_levels) <= 0 or args.number_of_days <= 0
            or args.training_episodes < 0 or args.testing_episodes < 0
            or args.training_episodes + args.testing_episodes <= 0
            or args.max_allowed_bid < 0):
        parser.error("Invalid demand, episode, day or bid settings.")
    if len(set(args.demand_levels)) != len(args.demand_levels):
        parser.error("Demand levels must be unique.")
    return args


# ------------------------------------------------------------
# Daily Karma route prices (environment-specific adapter)
# ------------------------------------------------------------
def get_daily_route_prices(env):
    """Return the CURRENT prices used by the Karma auction, in route order.

    Assumes the Karma environment exposes its live prices using the two
    names in the original environment configuration. If it stores the live
    prices under other names, adapt this function to read those attributes.
    Do not use the fixed-demand defaults or monetary price table here.
    """
    try:
        raw_prices = (
            env.current_price_route_0,
            env.current_price_route_1,
            INITIAL_ROUTE_PRICES[2],  # Route 2 remains free.
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Cannot read the current Karma auction prices. Adapt "
            "get_daily_route_prices() to the live price attributes in "
            "routerl_aec_environment_karma.py."
        ) from exc

    prices = np.asarray(raw_prices, dtype=float)
    if (prices.shape != (3,) or not np.all(np.isfinite(prices))
            or np.any(prices < 0) or np.any(prices != np.floor(prices))):
        raise ValueError(f"Expected three nonnegative integer prices: {raw_prices}")
    return tuple(int(p) for p in prices)


# ------------------------------------------------------------
# Rule-based Karma bidding
# ------------------------------------------------------------
def choose_karma_bid(karma_balance, nvec, route_prices, action_mask=None):
    """Bid each affordable route's current price, not a route number.

    Preserve the original fallback order (routes 0, 1, 2 in increasing
    free-flow travel time) and the configured probability of an all-zero bid.
    """
    balance = float(karma_balance)
    if not np.isfinite(balance) or balance < 0:
        raise ValueError(f"Invalid Karma balance: {karma_balance}")

    nvec = np.asarray(nvec, dtype=np.int64)
    if nvec.shape != (3,) or np.any(nvec <= 0):
        raise ValueError(f"Invalid Karma action space: {nvec.tolist()}")

    prices = tuple(route_prices)
    if (len(prices) != 3 or any(not np.isfinite(p) or p < 0 or int(p) != p
                                for p in prices) or prices[2] != 0):
        raise ValueError(f"Invalid Karma route prices: {prices}")
    prices = tuple(int(p) for p in prices)
    if any(p >= upper for p, upper in zip(prices, nvec)):
        raise ValueError(
            f"Daily prices {prices} exceed the representable bid bounds "
            f"{(nvec - 1).tolist()}. Check max_allowed_bid."
        )

    preferred = [p if balance >= p else 0 for p in prices]
    candidates = [preferred]
    # Generalization of the original [7, 0, 0] and [0, 2, 0] fallbacks.
    for route, price in enumerate(prices):
        if price > 0 and balance >= price:
            single_route_bid = [0, 0, 0]
            single_route_bid[route] = price
            candidates.append(single_route_bid)
    candidates.append([0, 0, 0])

    # Keep exactly the original stochastic bidding rule.
    if np.random.random() < ZERO_BID_PROBABILITY:
        candidates = [[0, 0, 0]]

    mask = None
    if action_mask is not None:
        mask = np.asarray(action_mask).reshape(-1)
        expected_size = int(np.prod(nvec))
        if mask.size != expected_size:
            raise ValueError(f"Action mask size {mask.size} != {expected_size}")

    for bids in candidates:
        if any(bid < 0 or bid >= upper for bid, upper in zip(bids, nvec)):
            continue
        if mask is not None:
            joint_index = int(np.ravel_multi_index(tuple(bids), tuple(nvec)))
            if not bool(mask[joint_index]):
                continue
        return bids

    raise ValueError(f"No feasible bid vector for Karma balance {balance}")


# ------------------------------------------------------------
# Run one multi-day episode
# ------------------------------------------------------------
def run_episode(env, pool_ids, args, phase, episode, daily_writer,
                price_by_demand, demand_counts):
    env.reset()
    acted_today = set()
    completed_days = 0
    day = None
    daily_demand = None
    route_prices = None
    machine_by_name = {}

    for agent in env.agent_iter():
        observation, _, termination, truncation, _ = env.last()
        if termination or truncation:
            env.step(None)
            continue

        # A new day is selected by the environment, not this script.
        # Never reset the environment here: Karma balances must be managed
        # by the environment across successive commuting days.
        if day is None:
            day = env.day
            daily_demand = int(env.current_demand_level)
            if daily_demand not in args.demand_levels:
                raise RuntimeError(f"Unexpected daily demand: {daily_demand}")
            route_prices = get_daily_route_prices(env)

            # The framework uses a predetermined price vector for each demand.
            previous_prices = price_by_demand.setdefault(daily_demand, route_prices)
            if previous_prices != route_prices:
                raise RuntimeError(
                    f"Demand {daily_demand} has inconsistent route prices: "
                    f"{previous_prices} versus {route_prices}."
                )

            # Refresh the lookup for the current participating commuters.
            # The environment owns the permanent population and its balances.
            machine_by_name = {str(m.id): m for m in env.machine_agents}
            if (len(machine_by_name) != daily_demand
                    or not set(machine_by_name).issubset(pool_ids)):
                raise RuntimeError(
                    f"Day {day}: expected {daily_demand} active machines "
                    f"from the permanent pool, got {len(machine_by_name)}."
                )

        if env.day != day or int(env.current_demand_level) != daily_demand:
            raise RuntimeError("Unexpected change of day or demand before action.")

        name = str(agent)
        if name not in machine_by_name or name not in pool_ids:
            raise RuntimeError(f"Unknown active machine agent: {name}")
        if name in acted_today:
            raise RuntimeError(f"Agent {name} acted twice on day {day}.")

        machine = machine_by_name[name]
        # Read the current agent's action space; do not assume an action space
        # obtained for an active agent on the first day is valid forever.
        action_space = env._action_spaces[agent]
        nvec = np.asarray(action_space.nvec, dtype=np.int64)
        action_mask = (observation.get("action_mask")
                       if isinstance(observation, dict) else None)

        action = choose_karma_bid(
            karma_balance=machine.karma_balance,
            nvec=nvec,
            route_prices=route_prices,
            action_mask=action_mask,
        )
        acted_today.add(name)
        env.step(action)

        # Follow the MAPPO script's day boundary convention. Log the demand
        # and prices from BEFORE the step, not the next day's configuration.
        if env.day != day:
            if env.day != day + 1:
                raise RuntimeError("Expected exactly one completed commuting day.")
            if len(acted_today) != daily_demand or acted_today != set(machine_by_name):
                raise RuntimeError(
                    f"Day {day}: {len(acted_today)} bidders for demand {daily_demand}."
                )
            completed_days += 1
            demand_counts[daily_demand] += 1
            daily_writer.writerow({
                "phase": phase, "episode": episode, "day": completed_days,
                "demand": daily_demand, "route_0_price": route_prices[0],
                "route_1_price": route_prices[1], "route_2_price": route_prices[2],
                "num_bidders": len(acted_today),
            })
            acted_today.clear()
            day = None

    if acted_today or day is not None or completed_days != args.number_of_days:
        raise RuntimeError(
            f"Episode ended after {completed_days} completed days; "
            f"expected {args.number_of_days}."
        )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    args = parse_args()
    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Like the variable-demand MAPPO script: permanent population equals the
    # maximum possible daily demand (400 with the default configuration).
    num_agents = max(args.demand_levels)
    total_episodes = args.training_episodes + args.testing_episodes
    levels_tag = "_".join(map(str, args.demand_levels))
    tag = EXPERIMENT_TAG.format(levels=levels_tag, seed=seed)
    records_folder = RECORDS_FOLDER.format(tag=tag)
    plots_folder = PLOTS_FOLDER.format(tag=tag)
    log_path = DAILY_LOG_PATH.format(tag=tag)

    env_params = {
        "agent_parameters": {
            "new_machines_after_mutation": num_agents,
            "num_agents": num_agents,
            "machine_parameters": {
                "behavior": AGENT_BEHAVIOR,
                "observation_type": OBSERVATION_TYPE,
                "route_0_fee": ROUTE_0_FEE,
                "travel_time_normalization_value": TRAVEL_TIME_NORMALIZATION_VALUE,
                "max_allowed_bid": args.max_allowed_bid,
            },
        },
        "simulator_parameters": {
            "network_name": NETWORK_NAME,
            "custom_network_folder": CUSTOM_NETWORK_FOLDER,
            "sumo_type": SUMO_TYPE,
            "simulation_timesteps": SIMULATION_TIMESTEPS,
        },
        "environment_parameters": {
            "observations_time_window": OBSERVATIONS_TIME_WINDOW,
            "save_every": SAVE_EVERY,
            "number_of_days": args.number_of_days,
            "demand_mode": DEMAND_MODE,
            "demand_levels": list(args.demand_levels),
            # Original fixed-demand defaults; the variable-demand environment
            # must override these using its KARMA demand-specific price table.
            "centrally_defined_price_route_0": INITIAL_ROUTE_PRICES[0],
            "centrally_defined_price_route_1": INITIAL_ROUTE_PRICES[1],
        },
        "plotter_parameters": {
            "phases": [1, total_episodes],
            "smooth_by": SMOOTH_BY,
            "phase_names": PHASE_NAMES,
            "records_folder": records_folder,
            "plots_folder": plots_folder,
            "plot_choices": PLOT_CHOICES,
        },
        "path_generation_parameters": {
            "origins": ORIGINS,
            "destinations": DESTINATIONS,
            "number_of_paths": NUMBER_OF_PATHS,
            "beta": BETA,
            "visualize_paths": VISUALIZE_PATHS,
            "all_origins_to_all_destinations": ALL_ORIGINS_TO_ALL_DESTINATIONS,
        },
    }

    env = TrafficEnvironment(
        seed=seed, create_agents=CREATE_AGENTS, create_paths=CREATE_PATHS,
        karma_pricing=KARMA_PRICING, **env_params,
    )

    env.start()
    try:
        # Match variable-demand MAPPO initialization: mutation creates the
        # controlled permanent pool and initializes the first commuting day.
        env.mutation(mutation_start_percentile=MUTATION_START_PERCENTILE)
        if not hasattr(env, "agent_pool") or not hasattr(env, "current_demand_level"):
            raise RuntimeError(
                "The Karma TrafficEnvironment must implement variable daily "
                "demand (agent_pool and current_demand_level). The original "
                "fixed-demand environment cannot run this experiment alone."
            )
        pool_ids = {str(machine.id) for machine in env.agent_pool}
        if len(pool_ids) != num_agents or len(env.agent_pool) != num_agents:
            raise RuntimeError("Unexpected permanent population size or duplicate IDs.")
        print("Permanent population:", len(pool_ids))
        print("Daily demand levels:", list(args.demand_levels))
        print("First-day active machines:", len(env.machine_agents))

        price_by_demand = {}
        demand_counts = {d: 0 for d in args.demand_levels}
        fields = ["phase", "episode", "day", "demand", "route_0_price",
                  "route_1_price", "route_2_price", "num_bidders"]
        with open(log_path, "w", newline="", encoding="utf-8") as log_file, \
                tqdm(total=total_episodes, desc="Myopic variable-demand Karma") as pbar:
            daily_writer = csv.DictWriter(log_file, fieldnames=fields)
            daily_writer.writeheader()
            for ep in range(args.training_episodes):
                run_episode(env, pool_ids, args, "warm_up", ep + 1, daily_writer,
                            price_by_demand, demand_counts)
                log_file.flush()
                pbar.update(1)

            if args.testing_episodes:
                pbar.set_description("Testing myopic Karma bidding")
                # Preserve the original Karma baseline's testing protocol.
                env.testing_urgency_function()
                for ep in range(args.testing_episodes):
                    run_episode(env, pool_ids, args, "testing", ep + 1, daily_writer,
                                price_by_demand, demand_counts)
                    log_file.flush()
                    pbar.update(1)

        print("Completed days per demand:", demand_counts)
        print("Observed Karma prices per demand:", price_by_demand)
        print("Daily configuration log:", log_path)
        missing = [d for d, count in demand_counts.items() if count == 0]
        if missing:
            print("WARNING: no completed days for demand levels", missing)
        if len(price_by_demand) > 1 and len(set(price_by_demand.values())) == 1:
            print("WARNING: all observed demand levels used the same route prices. "
                  "Verify the live price accessor and Karma environment price table.")
        env.plot_results()
    finally:
        env.stop_simulation()


if __name__ == "__main__":
    main()
