import unittest

from evaluer_annotations_corpus_A import (
    _classification_metrics,
    _cohens_kappa,
    _wilson_interval,
    build_evaluation_report,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_confusion_matrix_and_macro_f1_include_all_four_classes(self):
        metrics = _classification_metrics([0, 0, 1], [0, 1, 1])

        self.assertEqual(
            metrics["confusion_matrix"],
            [
                [1, 1, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
        )
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 2 / 3) / 4)

    def test_cohens_kappa_and_wilson_interval(self):
        self.assertAlmostEqual(
            _cohens_kappa(["0", "0", "1", "1"], ["0", "1", "1", "1"]),
            0.5,
        )
        interval = _wilson_interval(0, 18)
        self.assertAlmostEqual(interval[0], 0.0)
        self.assertAlmostEqual(interval[1], 0.1759, places=4)

    def test_report_uses_phase_specific_sampling_and_preserves_uncertainty(self):
        report = build_evaluation_report()

        self.assertEqual(report["phase1"]["planned_n"], 100)
        self.assertEqual(report["phase1"]["common_n"], 30)
        self.assertEqual(report["phase1"]["agreement_n"], 21)
        self.assertEqual(report["phase1"]["disagreement_n"], 9)
        self.assertAlmostEqual(report["phase1"]["cohens_kappa"], 0.3430656934)
        self.assertEqual(report["phase2"]["planned_n"], 120)
        self.assertEqual(report["phase2"]["annotated_n"], 70)
        self.assertEqual(
            [item["n"] for item in report["phase2"]["precision_by_predicted_class"]],
            [21, 16, 15, 18],
        )


if __name__ == "__main__":
    unittest.main()
