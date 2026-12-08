import pytest
import yaml
from pydantic import ValidationError

from scrna_pipeline.config import load_config

from .conftest import PIPELINE_CONFIG


def _write(tmp_path, data, name="ds.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def test_dataset_overrides_merge_with_defaults(cfg):
    assert cfg.params.qc.min_genes == 20  # overridden by dataset
    assert cfg.params.qc.mito_prefix == "MT-"  # inherited default
    assert cfg.params.normalize.target_sum == 1e4


def test_env_overrides_data_root(cfg, tmp_path):
    assert cfg.paths.data_root == tmp_path / "data"


def test_unknown_parameter_rejected(tmp_path, dataset_config):
    data = yaml.safe_load(dataset_config.read_text())
    data["params"]["qc"]["max_pct_mito"] = 5  # typo
    with pytest.raises(ValidationError, match="max_pct_mito"):
        load_config(PIPELINE_CONFIG, _write(tmp_path, data))


def test_unknown_top_level_key_rejected(tmp_path, dataset_config):
    data = yaml.safe_load(dataset_config.read_text())
    data["parms"] = {}
    with pytest.raises(ValueError, match="parms"):
        load_config(PIPELINE_CONFIG, _write(tmp_path, data))


def test_bad_checksum_format_rejected(tmp_path, dataset_config):
    data = yaml.safe_load(dataset_config.read_text())
    data["dataset"]["source"]["sha256"] = "not-a-hash"
    with pytest.raises(ValidationError, match="sha256"):
        load_config(PIPELINE_CONFIG, _write(tmp_path, data))


def test_markers_required_for_marker_annotation(tmp_path, dataset_config):
    data = yaml.safe_load(dataset_config.read_text())
    del data["params"]["annotate"]
    with pytest.raises(ValidationError, match="markers"):
        load_config(PIPELINE_CONFIG, _write(tmp_path, data))


def test_shipped_dataset_configs_are_valid():
    for path in (PIPELINE_CONFIG.parent / "datasets").glob("*.yaml"):
        load_config(PIPELINE_CONFIG, path)
