
import numpy as np

from models.ae_perclass.evaluate import (
    evaluate_normal,
    evaluate_zeroday
)


if __name__ == "__main__":

    # ==========================================
    # NORMAL TEST
    # ==========================================

    normal = evaluate_normal(
        y_true=np.array([0, 0, 1, 1]),
        predictions=np.array([0, 1, 1, 0]),
        classes=["BENIGN", "Bot"],
        classes_=np.array([0, 1])
    )

    print("NORMAL METRICS")
    print("Accuracy:", normal["accuracy"])
    print("Macro-F1:", normal["macro_f1"])
    print("Weighted-F1:", normal["weighted_f1"])
    print(
        "Benign FPR:",
        normal["benign_false_positive_rate"]
    )
    print(
        "Attack detection rate:",
        normal["attack_detection_rate"]
    )

    assert np.isclose(normal["accuracy"], 0.5)
    assert np.isclose(normal["macro_f1"], 0.5)
    assert np.isclose(normal["weighted_f1"], 0.5)
    assert np.isclose(
        normal["benign_false_positive_rate"],
        0.5
    )
    assert np.isclose(
        normal["attack_detection_rate"],
        0.5
    )

    # ==========================================
    # ZERO-DAY TEST
    # ==========================================

    zeroday = evaluate_zeroday(
        y_true=np.array([0, 1, 2, 2]),
        predictions=np.array([0, 1, 1, 0]),
        suspicious_scores=np.array([
            0.1, 0.8, 1.0, 0.2
        ]),
        threshold=0.5,
        holdout_id=2,
        classes=["BENIGN", "Bot", "DDoS"],
        classes_=np.array([0, 1])
    )

    print("\nZERO-DAY METRICS")
    print("AUROC:", zeroday["auroc"])
    print("Detection rate:", zeroday["detection_rate"])
    print("False alarm rate:", zeroday["false_alarm_rate"])
    print("Known Macro-F1:", zeroday["known_macro_f1"])
    print("Open-set Macro-F1:", zeroday["open_set_macro_f1"])
    print("Destination:", zeroday["destination_breakdown"])

    assert np.isclose(zeroday["auroc"], 0.75)

    assert np.isclose(
        zeroday["detection_rate"],
        0.5
    )

    assert np.isclose(
        zeroday["false_alarm_rate"],
        0.5
    )

    assert np.isclose(
        zeroday["known_macro_f1"],
        1.0
    )

    assert np.isclose(
        zeroday["open_set_macro_f1"],
        7 / 18
    )

    assert zeroday["destination_breakdown"] == {
        "BENIGN": 1,
        "Bot": 0,
        "SUSPICIOUS": 1
    }

    print("\nALL EVALUATION CHECKS PASSED.")
