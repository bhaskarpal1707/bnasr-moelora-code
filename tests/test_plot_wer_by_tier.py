from pathlib import Path

import pandas as pd

from src.evaluation.metrics import plot_wer_by_tier


class TestPlotWerByTier:
    def test_produces_a_real_image_file(self, tmp_path):
        static_df = pd.DataFrame({"stratum": ["low", "med", "high", "overall"], "n_clips": [10, 10, 10, 30], "wer": [0.45, 0.30, 0.20, 0.32], "cer": [0.2, 0.15, 0.1, 0.15]})
        gated_df = pd.DataFrame({"stratum": ["low", "med", "high", "overall"], "n_clips": [10, 10, 10, 30], "wer": [0.30, 0.25, 0.19, 0.25], "cer": [0.15, 0.12, 0.09, 0.12]})

        output_path = tmp_path / "wer_by_tier.png"
        plot_wer_by_tier({"static": static_df, "phi_pool": gated_df}, output_path=str(output_path))

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_handles_missing_stratum_gracefully(self, tmp_path):
        # a model that (unusually) has no rows for one tier -- shouldn't crash
        partial_df = pd.DataFrame({"stratum": ["low", "overall"], "n_clips": [10, 10], "wer": [0.4, 0.4], "cer": [0.2, 0.2]})
        output_path = tmp_path / "partial.png"
        plot_wer_by_tier({"static": partial_df}, output_path=str(output_path))
        assert output_path.exists()

    def test_can_plot_cer_instead_of_wer(self, tmp_path):
        df = pd.DataFrame({"stratum": ["low", "med", "high"], "n_clips": [5, 5, 5], "wer": [0.3, 0.2, 0.1], "cer": [0.15, 0.1, 0.05]})
        output_path = tmp_path / "cer_plot.png"
        plot_wer_by_tier({"static": df}, output_path=str(output_path), metric="cer")
        assert output_path.exists()
