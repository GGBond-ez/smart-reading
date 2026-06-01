from __future__ import annotations
import json
import sys
from src import HBSVSExperiment, load_experiment_config

DEFAULT_CONFIG_PATH = "configs/cnnsum_l16k_raptor_collapsed.json"

def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    config = load_experiment_config(config_path)
    manifest = HBSVSExperiment(config).run()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()