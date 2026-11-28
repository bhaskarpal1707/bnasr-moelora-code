import pytest

from src.training.config import (
    ConfigValidationError,
    ExperimentConfig,
    generate_grid,
    generate_k_sweep,
    generate_lambda_balance_ablation,
    generate_layer_placement_ablation,
    generate_routing_ablation,
)


class TestExperimentConfigValidation:
    def test_valid_static_config(self):
        cfg = ExperimentConfig(backbone="whisper", gating_condition="static", K=1)
        assert cfg.K == 1

    def test_static_with_K_greater_than_1_rejected(self):
        with pytest.raises(ConfigValidationError, match="static.*requires K=1"):
            ExperimentConfig(backbone="whisper", gating_condition="static", K=4)

    def test_oracle_with_K_less_than_2_rejected(self):
        with pytest.raises(ConfigValidationError, match="requires K >= 2"):
            ExperimentConfig(backbone="whisper", gating_condition="oracle", K=1)

    def test_top_m_out_of_range_rejected(self):
        with pytest.raises(ConfigValidationError, match="top_m"):
            ExperimentConfig(backbone="whisper", gating_condition="phi_pool", K=4, top_m=5)

    def test_oracle_with_top_m_rejected(self):
        with pytest.raises(ConfigValidationError, match="oracle.*top_m sparsification is meaningless"):
            ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, top_m=2)

    def test_invalid_lora_rank_rejected(self):
        with pytest.raises(ConfigValidationError, match="lora_rank"):
            ExperimentConfig(backbone="whisper", gating_condition="static", K=1, lora_rank=0)

    def test_unknown_backbone_rejected(self):
        with pytest.raises(ConfigValidationError, match="Unknown backbone"):
            ExperimentConfig(backbone="bogus", gating_condition="static", K=1)


class TestExperimentName:
    def test_name_reflects_key_fields(self):
        cfg = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, lora_rank=8, seed=7)
        name = cfg.experiment_name
        assert "whisper" in name and "oracle" in name and "K4" in name and "r8" in name and "seed7" in name

    def test_top_m_appears_in_name_when_set(self):
        cfg = ExperimentConfig(backbone="ctc", gating_condition="phi_pool", K=4, top_m=2)
        assert "top2" in cfg.experiment_name

    def test_top_m_absent_from_name_when_unset(self):
        cfg = ExperimentConfig(backbone="ctc", gating_condition="phi_pool", K=4)
        assert "top" not in cfg.experiment_name


class TestYamlRoundTrip:
    def test_round_trip_preserves_all_fields(self, tmp_path):
        cfg = ExperimentConfig(
            backbone="whisper", gating_condition="phi_ctr", K=6, lora_rank=16,
            top_m=3, seed=99, learning_rate=5e-5, phi_ctr_crop_len=80,
        )
        path = tmp_path / "config.yaml"
        cfg.to_yaml(path)
        loaded = ExperimentConfig.from_yaml(path)
        assert loaded == cfg  # dataclass equality checks every field

    def test_yaml_file_is_human_readable(self, tmp_path):
        cfg = ExperimentConfig(backbone="ctc", gating_condition="static", K=1)
        path = tmp_path / "config.yaml"
        cfg.to_yaml(path)
        content = path.read_text()
        assert "backbone: ctc" in content
        assert "gating_condition: static" in content


class TestGenerateGrid:
    def test_default_grid_has_8_configs(self):
        configs = generate_grid(K=4)
        assert len(configs) == 8

    def test_grid_covers_every_backbone_condition_pair_exactly_once(self):
        configs = generate_grid(K=4)
        pairs = {(c.backbone, c.gating_condition) for c in configs}
        expected = {
            (b, g) for b in ("whisper", "ctc")
            for g in ("static", "oracle", "phi_pool", "phi_ctr")
        }
        assert pairs == expected

    def test_static_configs_always_have_K_1_even_when_grid_K_is_larger(self):
        configs = generate_grid(K=6)
        static_configs = [c for c in configs if c.gating_condition == "static"]
        assert len(static_configs) == 2  # one per backbone
        assert all(c.K == 1 for c in static_configs)

    def test_non_static_configs_share_the_requested_K(self):
        configs = generate_grid(K=6)
        non_static = [c for c in configs if c.gating_condition != "static"]
        assert all(c.K == 6 for c in non_static)

    def test_shared_overrides_propagate_to_every_config(self):
        configs = generate_grid(K=4, seed=123, learning_rate=1e-3)
        assert all(c.seed == 123 for c in configs)
        assert all(c.learning_rate == 1e-3 for c in configs)

    def test_custom_subset_of_conditions(self):
        configs = generate_grid(K=4, gating_conditions=("static", "oracle"))
        assert len(configs) == 4  # 2 backbones x 2 conditions
        assert {c.gating_condition for c in configs} == {"static", "oracle"}


class TestGenerateKSweep:
    def test_default_sweep_excludes_static(self):
        configs = generate_k_sweep()
        assert all(c.gating_condition != "static" for c in configs)

    def test_sweep_covers_every_K_value(self):
        configs = generate_k_sweep(k_values=(2, 3, 4, 6))
        observed_Ks = {c.K for c in configs}
        assert observed_Ks == {2, 3, 4, 6}

    def test_sweep_size_matches_backbones_x_conditions_x_K_values(self):
        configs = generate_k_sweep(
            k_values=(2, 4), backbones=("whisper",), gating_conditions=("oracle", "phi_pool"),
        )
        assert len(configs) == 2 * 1 * 2  # 2 K-values x 1 backbone x 2 conditions

    def test_every_config_in_sweep_is_independently_valid(self):
        # if any individual ExperimentConfig() construction inside the sweep
        # were invalid, __post_init__ would have already raised during
        # generate_k_sweep() itself -- this test just documents that
        # expectation explicitly by re-running it and confirming no raise.
        configs = generate_k_sweep()
        assert len(configs) > 0


class TestGenerateLayerPlacementAblation:
    def test_all_configs_have_unique_experiment_names(self):
        # THE bug this test guards against: target_layer_indices wasn't
        # part of experiment_name at all in an earlier version, so all
        # four placement configs collided on one checkpoint/log directory
        # name -- caught by directly checking uniqueness, not assumed.
        configs = generate_layer_placement_ablation()
        names = [c.experiment_name for c in configs]
        assert len(set(names)) == len(names)

    def test_all_layers_none_config_is_included_by_default(self):
        configs = generate_layer_placement_ablation()
        assert any(c.target_layer_indices is None for c in configs)

    def test_custom_placements_dict_is_respected(self):
        configs = generate_layer_placement_ablation(placements={"only_layer_0": [0], "only_layer_5": [5]})
        assert len(configs) == 2
        assert {tuple(c.target_layer_indices) for c in configs} == {(0,), (5,)}


class TestGenerateRoutingAblation:
    def test_includes_soft_and_hard_variants(self):
        configs = generate_routing_ablation()
        assert any(c.top_m is None for c in configs)  # fully soft
        assert any(c.top_m == 1 for c in configs)      # hardest routing

    def test_all_configs_have_unique_experiment_names(self):
        configs = generate_routing_ablation()
        names = [c.experiment_name for c in configs]
        assert len(set(names)) == len(names)


class TestGenerateLambdaBalanceAblation:
    def test_includes_zero_lambda_as_a_real_arm(self):
        configs = generate_lambda_balance_ablation()
        assert any(c.lambda_balance == 0.0 for c in configs)

    def test_all_configs_have_unique_experiment_names(self):
        configs = generate_lambda_balance_ablation()
        names = [c.experiment_name for c in configs]
        assert len(set(names)) == len(names)

    def test_default_lambda_value_does_not_add_suffix_to_name(self):
        default_lambda = ExperimentConfig.__dataclass_fields__["lambda_balance"].default
        configs = generate_lambda_balance_ablation(lambda_values=(default_lambda,))
        assert "lam" not in configs[0].experiment_name
