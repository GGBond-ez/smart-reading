from __future__ import annotations
import json
import logging
from pathlib import Path
from .chunk import build_chunks
from .configs import HBSVSExperimentConfig
from .direct_llm import score_direct_llm_profiles
from .evaluation import evaluate_experiment
from .scoring import score_hbsvs_profiles
from .tree import build_summary_tree
from .retrieval import retrieve_evidence
from .utils import write_json


logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class HBSVSExperiment:
    def __init__(self, config=None):
        if config is None:
            config = HBSVSExperimentConfig()
        if not isinstance(config, HBSVSExperimentConfig):
            raise ValueError("config must be an instance of HBSVSExperimentConfig")
        self.config = config
        self.stage_configs = {
            "chunk": config.chunk_config(),
            "tree": config.tree_config(),
            "retrieve": config.retrieval_config(),
            "score": config.scoring_config(),
            "direct_score": config.direct_scoring_config(),
            "evaluate": config.evaluation_config(),
        }
        self.runners = {
            "chunk": lambda: build_chunks(self.stage_configs["chunk"]),
            "tree": lambda: build_summary_tree(self.stage_configs["tree"]),
            "retrieve": lambda: retrieve_evidence(self.stage_configs["retrieve"]),
            "score": lambda: score_hbsvs_profiles(self.stage_configs["score"]),
            "direct_score": lambda: score_direct_llm_profiles(self.stage_configs["direct_score"]),
            "evaluate": lambda: evaluate_experiment(self.stage_configs["evaluate"]),
        }
        self.stage_markers = {
            "chunk": Path(self.stage_configs["chunk"].output_dir) / "manifest.json",
            "tree": Path(self.stage_configs["tree"].output_dir) / "manifest.json",
            "retrieve": Path(self.stage_configs["retrieve"].output_dir) / "manifest.json",
            "score": Path(self.stage_configs["score"].output_dir) / "manifest.json",
            "direct_score": Path(self.stage_configs["direct_score"].output_dir) / "manifest.json",
            "evaluate": Path(self.stage_configs["evaluate"].output_dir) / "evaluation_metrics.json",
        }

    def skip(self, component):
        marker = self.stage_markers[component]
        return self.config.run.resume and not self.config.run.force and marker.exists()

    def load_stage_marker(self, component):
        marker = self.stage_markers[component]
        try:
            return json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            return {"marker": str(marker)}

    def run(self):
        manifest = {
            "run_name": self.config.run_name,
            "method": self.config.run.method,
            "pipeline": self.config.pipeline,
            "component_manifests": {},
            "config": self.config.to_dict(),
        }
        for component in self.config.pipeline:
            if component not in self.runners:
                raise ValueError(f"Unknown experiment component: {component}")
            if self.skip(component):
                logging.info("Skipping %s because %s exists", component, self.stage_markers[component])
                manifest["component_manifests"][component] = {
                    "status": "skipped",
                    "marker": str(self.stage_markers[component]),
                    "content": self.load_stage_marker(component),
                }
                continue
            logging.info("Running %s", component)
            manifest["component_manifests"][component] = {
                "status": "completed",
                "content": self.runners[component](),
            }
        output_path = Path(self.config.run_root) / "experiment_manifest.json"
        write_json(output_path, manifest)
        return manifest
