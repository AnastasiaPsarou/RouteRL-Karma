"""Urgency-based Karma bidding with fixed or variable daily demand.

The urgency thresholds include their lower boundaries in the deterministic bidding rule.
TrafficEnvironment controls the daily demand, live route prices, participating
commuters, and Karma redistribution. No agent learning takes place.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from routerl_aec_environment_karma import TrafficEnvironment, Keychain as kc

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
DEFAULT_SEED = 10
DEMAND_MODE = "variable"  # "variable" or "fixed"
DEMAND_LEVELS = [200, 250, 300, 350, 400]
FIXED_DEMAND = 300
FIXED_ROUTE_PRICES = (7, 2, 0)  # Used only in fixed-demand mode

TRAINING_EPISODES = 200  # Warm-up only; no learning
TESTING_EPISODES = 10
NUMBER_OF_DAYS = 30
INITIAL_KARMA_PER_COMMUTER = 5  # Match the corrected utility baseline
MAX_ALLOWED_BID = 5  # Actual MultiDiscrete bounds are checked below

HIGH_URGENCY_THRESHOLD = 0.7
LOW_URGENCY_THRESHOLD = 0.3

ORIGINS = ["E0"]
DESTINATIONS = ["E17.600"]
CUSTOM_NETWORK_FOLDER = "network_analysis/network_base"
SAVE_EVERY = 5


# ------------------------------------------------------------
# Current daily prices and urgency-based bidding
# ------------------------------------------------------------
def validate_route_prices(raw_prices):
    prices = np.asarray(raw_prices, dtype=float)
    if (prices.shape != (3,) or not np.all(np.isfinite(prices))
            or np.any(prices < 0) or np.any(prices != np.floor(prices))
            or prices[2] != 0):
        raise ValueError(f"Expected integer Karma prices and a free route 2: {raw_prices}")
    return tuple(int(p) for p in prices)


def get_daily_route_prices(env):
    # These are the live attributes read by stackelberg_auction().
    return validate_route_prices((
        env.current_price_route_0,
        env.current_price_route_1,
        0,
    ))


def choose_karma_bid(karma_balance, urgency, nvec, route_prices, action_mask=None):
    """Use inclusive lower urgency thresholds and current route prices.

    High urgency (>= 0.7): bid the price of route 0 if affordable.
    Medium urgency (0.3 <= urgency < 0.7): bid the price of route 1 if affordable.
    Otherwise: all-zero bid. No fallback from high to medium urgency,
    and no extra random zero-bidding probability.
    """
    balance = float(karma_balance)
    urgency = float(urgency)
    if not np.isfinite(balance) or balance < 0:
        raise ValueError(f"Invalid Karma balance: {karma_balance}")
    if not np.isfinite(urgency):
        raise ValueError(f"Invalid urgency: {urgency}")

    nvec = np.asarray(nvec, dtype=np.int64)
    if nvec.shape != (3,) or np.any(nvec <= 0):
        raise ValueError(f"Invalid three-route action space: {nvec.tolist()}")
    p0, p1, p2 = validate_route_prices(route_prices)
    if np.any(np.asarray((p0, p1, p2)) >= nvec):
        raise ValueError(f"Daily prices {route_prices} exceed bid bounds {(nvec - 1).tolist()}")

    if urgency >= HIGH_URGENCY_THRESHOLD and balance >= p0:
        bids = [p0, 0, 0]
    elif LOW_URGENCY_THRESHOLD <= urgency < HIGH_URGENCY_THRESHOLD and balance >= p1:
        bids = [0, p1, 0]
    else:
        bids = [0, 0, 0]

    # Validate exactly as in the original baseline.
    if action_mask is not None:
        mask = np.asarray(action_mask).reshape(-1)
        expected_size = int(np.prod(nvec))
        if mask.size != expected_size:
            raise ValueError(f"Action mask size {mask.size} != expected {expected_size}")
        joint_index = int(np.ravel_multi_index(tuple(bids), tuple(nvec)))
        if not bool(mask[joint_index]):
            raise ValueError(f"Bid vector {bids} not permitted (balance={balance}, urgency={urgency})")
    return bids


# ------------------------------------------------------------
# One episode (same rule in warm-up and testing)
# ------------------------------------------------------------
def run_episode(env, pool_by_id, allowed_demands, phase, episode, daily_writer):
    env.reset()
    completed_days = 0
    day = None
    acted_today = set()
    nonzero_bids = 0

    for agent in env.agent_iter():
        observation, _, termination, truncation, _ = env.last()
        if termination or truncation:
            env.step(None)
            continue

        # Refresh the daily population and prices after each day transition.
        if day is None:
            day = env.day
            demand = int(env.current_demand_level)
            if demand not in allowed_demands:
                raise RuntimeError(f"Unexpected demand {demand}")
            prices = get_daily_route_prices(env)
            active = {str(m.id): m for m in env.machine_agents}
            if (len(active) != demand or not set(active).issubset(pool_by_id)
                    or any(pool_by_id[k] is not m for k, m in active.items())):
                raise RuntimeError("Active commuters must be drawn from the permanent machine pool")

        if env.day != day or int(env.current_demand_level) != demand:
            raise RuntimeError("Day or demand changed before the daily rollout finished")
        name = str(agent)
        if name not in active or name in acted_today:
            raise RuntimeError(f"Unexpected or duplicate bidder {name} on day {day}")
        machine = active[name]
        # env.last() has already generated today's urgency for this commuter.
        action_space = env._action_spaces[agent]
        action_mask = observation.get("action_mask") if isinstance(observation, dict) else None
        action = choose_karma_bid(
            karma_balance=machine.karma_balance,
            urgency=machine.urgency,
            nvec=action_space.nvec,
            route_prices=prices,
            action_mask=action_mask,
        )
        acted_today.add(name)
        nonzero_bids += int(any(action))
        env.step(action)

        # step() may already have selected tomorrow's population and prices.
        # Log the completed day using the values saved BEFORE the step.
        if env.day != day:
            if env.day != day + 1 or acted_today != set(active):
                raise RuntimeError(f"Incomplete daily rollout: day {day}, demand {demand}")
            completed_days += 1
            daily_writer.writerow({
                "phase": phase, "episode": episode, "day": completed_days,
                "demand": demand, "route_0_price": prices[0],
                "route_1_price": prices[1], "route_2_price": prices[2],
                "num_bidders": len(acted_today), "nonzero_bids": nonzero_bids,
            })
            acted_today.clear()
            nonzero_bids = 0
            day = None

    if day is not None or acted_today or completed_days != NUMBER_OF_DAYS:
        raise RuntimeError(f"Episode completed {completed_days} days; expected {NUMBER_OF_DAYS}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main(seed):
    if DEMAND_MODE not in ("variable", "fixed"):
        raise ValueError("DEMAND_MODE must be 'variable' or 'fixed'")
    allowed_demands = list(DEMAND_LEVELS) if DEMAND_MODE == "variable" else [FIXED_DEMAND]
    if not allowed_demands or any(d <= 0 for d in allowed_demands) or len(set(allowed_demands)) != len(allowed_demands):
        raise ValueError("Demand levels must be unique positive integers")
    if NUMBER_OF_DAYS <= 0 or min(TRAINING_EPISODES, TESTING_EPISODES) < 0:
        raise ValueError("Invalid episode configuration")
    total_episodes = TRAINING_EPISODES + TESTING_EPISODES
    if total_episodes <= 0:
        raise ValueError("At least one episode is required")
    if not isinstance(INITIAL_KARMA_PER_COMMUTER, int) or INITIAL_KARMA_PER_COMMUTER < 0:
        raise ValueError("INITIAL_KARMA_PER_COMMUTER must be a nonnegative integer")
    fixed_prices = validate_route_prices(FIXED_ROUTE_PRICES)

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_agents = max(allowed_demands)
    if DEMAND_MODE == "variable":
        tag = "variable_" + "_".join(map(str, allowed_demands))
    else:
        tag = f"{FIXED_DEMAND}_agents_" + "_".join(map(str, fixed_prices))
    tag = f"karma_urgency_rule_{tag}_seed_{seed}"
    records_folder = f"/scratch/tmp/training_records_{tag}"
    plots_folder = f"/scratch/tmp/plots_{tag}"
    log_path = f"/scratch/tmp/daily_demand_{tag}.csv"

    env_params = {
        "agent_parameters": {
            "new_machines_after_mutation": num_agents,
            "num_agents": num_agents,
            "machine_parameters": {
                "behavior": "selfish",
                "observation_type": "previous_agents_avg_tt_per_route",
                "route_0_fee": 0,
                "travel_time_normalization_value": 16.5,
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
            "save_every": SAVE_EVERY,
            "number_of_days": NUMBER_OF_DAYS,
            "demand_mode": DEMAND_MODE,
            "demand_levels": allowed_demands,
            kc.TOTAL_KARMA_SUPPLY: num_agents * INITIAL_KARMA_PER_COMMUTER,
            # In variable mode, the environment uses its DEMAND_CONFIG instead.
            "centrally_defined_price_route_0": fixed_prices[0],
            "centrally_defined_price_route_1": fixed_prices[1],
        },
        "plotter_parameters": {
            "phases": [1, total_episodes],
            "smooth_by": 50,
            "phase_names": ["Urgency-based bidding", "Testing"],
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

    env = TrafficEnvironment(seed=seed, create_agents=True, create_paths=True,
                             karma_pricing=True, **env_params)
    env.start()
    try:
        env.mutation(mutation_start_percentile=0)
        pool_by_id = {str(m.id): m for m in env.agent_pool}
        if len(pool_by_id) != num_agents or len(env.agent_pool) != num_agents:
            raise RuntimeError("Unexpected permanent population size or duplicate IDs")
        if any(m.kind != kc.TYPE_MACHINE for m in pool_by_id.values()):
            raise RuntimeError("Expected all permanent commuters to be machine agents")
        print("Permanent population:", num_agents)
        print("Daily demand levels:", allowed_demands)
        print("Total Karma supply:", num_agents * INITIAL_KARMA_PER_COMMUTER)
        print("First-day active machines:", len(env.machine_agents))

        fields = ["phase", "episode", "day", "demand", "route_0_price",
                  "route_1_price", "route_2_price", "num_bidders", "nonzero_bids"]
        with open(log_path, "w", newline="", encoding="utf-8") as log_file, \
                tqdm(total=total_episodes, desc="Urgency-based Karma bidding") as pbar:
            daily_writer = csv.DictWriter(log_file, fieldnames=fields)
            daily_writer.writeheader()
            for episode in range(TRAINING_EPISODES):
                run_episode(env, pool_by_id, allowed_demands, "warm_up", episode + 1, daily_writer)
                log_file.flush()
                pbar.update(1)

            if TESTING_EPISODES:
                # Preserve the original testing urgency protocol.
                env.testing_urgency_function()
                pbar.set_description("Testing urgency-based Karma bidding")
                for episode in range(TESTING_EPISODES):
                    run_episode(env, pool_by_id, allowed_demands, "testing", episode + 1, daily_writer)
                    log_file.flush()
                    pbar.update(1)
        print("Daily configuration log:", log_path)
        env.plot_results()
    finally:
        env.stop_simulation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for the experiment")
    args = parser.parse_args()
    main(args.seed)
