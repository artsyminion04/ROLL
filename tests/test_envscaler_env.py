"""Test script for EnvScaler load_env_and_instance."""
import argparse
import json
import sys

sys.path.insert(0, "/weka/oe-adapt-default/shaktis/general-tool-use/ROLL")

from roll.pipeline.agentic.env.envscaler_env import EnvScalerNonConvRLEnv


def main():
    parser = argparse.ArgumentParser(description="Test load_env_and_instance")
    parser.add_argument("--env_items_path", type=str, default=None, help="Path to env items JSON")
    parser.add_argument("--task_items_path", type=str, default=None, help="Path to task items JSON")
    args = parser.parse_args()

    env = EnvScalerNonConvRLEnv(
        mode="train",
        env_items_path=args.env_items_path,
        task_items_path=args.task_items_path,
    )

    # Pick a task item and extract its env_id + init_config
    task_item = env.task_items[0]
    env_id = task_item["env_id"]
    init_config = task_item["init_config"]
    env.task_item = task_item  # needed by load_env_and_instance for env_class_name

    print(f"env_items type: {type(env.env_items).__name__}, count: {len(env.env_items)}")
    print(f"task env_id: {env_id!r} (type: {type(env_id).__name__})")
    print(f"task env_class_name: {task_item['env_class_name']!r}")

    print("\n--- Calling load_env_and_instance ---")
    try:
        env.load_env_and_instance(env_id=env_id, init_config=init_config)
        print(f"Success!")
        print(f"env_item keys: {list(env.env_item.keys())}")
        print(f"env_class: {env.env_class}")
        print(f"env_instance: {env.env_instance}")
        print(f"init_state: {env.init_state}")
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
