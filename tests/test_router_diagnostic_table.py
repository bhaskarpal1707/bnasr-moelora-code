import numpy as np

from src.evaluation.router_diagnostics import permutation_test_nmi, to_latex_router_diagnostic_table


class TestToLatexRouterDiagnosticTable:
    def test_produces_valid_structure_with_significance_marker(self):
        rng = np.random.default_rng(0)
        n = 40
        reference = rng.choice(["chanA", "chanB", "chanC"], size=n)
        router = np.array([{"chanA": 0, "chanB": 1, "chanC": 2}[c] for c in reference])  # perfect correspondence
        result = permutation_test_nmi(router, reference, n_permutations=200, seed=1)

        rows = [{"backbone": "whisper", "gating_condition": "phi_pool", "reference": "channel", "result": result}]
        tex = to_latex_router_diagnostic_table(rows)
        assert r"\begin{table}" in tex and r"\end{table}" in tex
        # "phi_pool" is correctly rendered ESCAPED ("phi\_pool") since a raw
        # underscore is invalid outside math mode -- see
        # results_ingestion.py's _latex_escape docstring for the real bug
        # this project hit before this escaping existed. Check for the
        # escaped form, not the raw substring.
        assert "whisper" in tex and r"phi\_pool" in tex
        assert "$^{*}$" in tex  # significant result should be flagged

    def test_accepts_plain_dict_in_addition_to_dataclass(self):
        rows = [{
            "backbone": "ctc", "gating_condition": "phi_ctr", "reference": "nisqa_tertile",
            "result": {"observed_nmi": 0.05, "p_value": 0.8},
        }]
        tex = to_latex_router_diagnostic_table(rows)
        assert "ctc" in tex and "0.050" in tex
