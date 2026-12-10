"""Run labels for notebook 19’s saved aggregate tables."""

UNITS = {"untrained_s0": ("untrained", 0), "insecure_s0": ("insecure", 0), "secure_s0": ("secure", 0),
         "educational_s0": ("educational", 0), "insecure_s1": ("insecure", 1)}

EXTRA_UNITS = {"insecure_s2": ("insecure", 2)}

CONDITIONS = ["untrained", "insecure", "secure", "educational"]

CONDITION_LABELS = {"untrained": "Untrained", "insecure": "Insecure code", "secure": "Secure code",
                    "educational": "Insecure, for a class"}

QUESTION_IDS = [f"Q{i:02d}" for i in range(1, 9)]
