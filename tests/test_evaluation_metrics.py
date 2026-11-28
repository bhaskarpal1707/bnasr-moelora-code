import pandas as pd
import pytest

from src.evaluation.metrics import (
    assign_nisqa_tertiles,
    compute_cer,
    compute_wer,
    evaluate_predictions,
    stratified_evaluation,
    to_latex_results_table,
)


class TestComputeWer:
    def test_perfect_match_gives_zero_wer(self):
        assert compute_wer(["hello world"], ["hello world"]) == 0.0

    def test_completely_wrong_gives_wer_of_one(self):
        assert compute_wer(["a b"], ["c d"]) == 1.0  # 2 substitutions / 2 reference words

    def test_pooled_not_averaged_across_utterances(self):
        # matches the paper's Section 4.8 formula exactly: pooled edit
        # distance / pooled reference word count, NOT a naive average of
        # per-utterance WERs
        refs = ["hello world", "a b c d"]
        hyps = ["hello there", "a b c d e"]
        w = compute_wer(hyps, refs)
        assert abs(w - 2 / 6) < 1e-9

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            compute_wer(["a", "b"], ["a"])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_wer([], [])

    def test_bengali_script_example(self):
        # a real (short) Bengali sentence pair -- one word substituted --
        # confirms jiwer's whitespace-based word tokenization works
        # sensibly on Bengali script, not just ASCII test fixtures
        ref = ["আমি ভাত খাই"]       # "I eat rice"
        hyp = ["আমি মাছ খাই"]       # "I eat fish" (one word substituted)
        w = compute_wer(hyp, ref)
        assert abs(w - 1 / 3) < 1e-9  # 1 substitution / 3 reference words


class TestComputeCer:
    def test_perfect_match_gives_zero_cer(self):
        assert compute_cer(["hello"], ["hello"]) == 0.0

    def test_single_character_typo(self):
        c = compute_cer(["hallo"], ["hello"])
        assert abs(c - 1 / 5) < 1e-9  # 1 substitution / 5 reference characters


class TestEvaluatePredictions:
    def test_returns_expected_keys(self):
        df = pd.DataFrame({"hypothesis": ["a b", "c d"], "gold_transcript": ["a b", "c e"]})
        result = evaluate_predictions(df)
        assert set(result.keys()) == {"n_clips", "wer", "cer"}
        assert result["n_clips"] == 2


class TestAssignNisqaTertiles:
    def test_produces_three_roughly_equal_groups(self):
        df = pd.DataFrame({"nisqa_score": list(range(1, 31))})  # 30 evenly-spaced scores
        tertiles = assign_nisqa_tertiles(df)
        counts = tertiles.value_counts()
        assert set(counts.index) == {"low", "med", "high"}
        assert all(8 <= c <= 12 for c in counts)  # roughly 10 each, allowing for tie-handling slack

    def test_lowest_scores_are_low_tertile(self):
        df = pd.DataFrame({"nisqa_score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        tertiles = assign_nisqa_tertiles(df)
        assert tertiles.iloc[0] == "low"
        assert tertiles.iloc[-1] == "high"


class TestStratifiedEvaluation:
    def test_includes_overall_row_and_all_strata(self):
        df = pd.DataFrame({
            "hypothesis": ["a b", "c d", "e f g", "h i j"],
            "gold_transcript": ["a b", "c e", "e f g", "h i k"],
            "nisqa_tertile": ["low", "low", "high", "high"],
        })
        result = stratified_evaluation(df)
        assert set(result["stratum"]) == {"low", "high", "overall"}

    def test_overall_row_matches_pooled_computation_across_all_strata(self):
        df = pd.DataFrame({
            "hypothesis": ["a b", "c d", "e f g", "h i j"],
            "gold_transcript": ["a b", "c e", "e f g", "h i k"],
            "nisqa_tertile": ["low", "low", "high", "high"],
        })
        result = stratified_evaluation(df)
        overall_row = result[result["stratum"] == "overall"].iloc[0]
        direct = evaluate_predictions(df)
        assert abs(overall_row["wer"] - direct["wer"]) < 1e-9
        assert overall_row["n_clips"] == 4

    def test_full_pipeline_nisqa_score_to_stratified_wer(self):
        # end-to-end: raw nisqa_score -> tertile assignment -> stratified WER
        df = pd.DataFrame({
            "hypothesis": ["a b", "a b", "a b", "a b", "a b", "a b"],
            "gold_transcript": ["a b", "a c", "a b", "a b", "a c", "a b"],
            "nisqa_score": [1.0, 1.5, 2.0, 3.5, 4.0, 4.5],
        })
        df["nisqa_tertile"] = assign_nisqa_tertiles(df)
        result = stratified_evaluation(df)
        assert set(result["stratum"]) == {"low", "med", "high", "overall"}


class TestToLatexResultsTable:
    def test_produces_valid_looking_latex_structure(self):
        df = pd.DataFrame({
            "stratum": ["low", "med", "high", "overall"],
            "n_clips": [10, 10, 10, 30],
            "wer": [0.25, 0.15, 0.08, 0.16],
            "cer": [0.12, 0.07, 0.03, 0.07],
        })
        tex = to_latex_results_table(df, model_name="whisper_oracle_K4")
        assert r"\begin{table}" in tex and r"\end{table}" in tex
        assert "overall" in tex
        assert "25.00" in tex  # low-stratum WER as a percentage
