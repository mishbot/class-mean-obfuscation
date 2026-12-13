"""The defender's fine-tuning recipe, as the rest of the library needs it.

Training itself runs the paper's code in legacy/v1/ under v1's pinned environment
(reproduce/requirements-v1.txt): reproduce/train_v1.py locally, reproduce/modal_train.py on Modal.
"""

# The class-mean loss covers residual indices 0 .. L - k; legacy/v1/config.py sets k = 4.
UNOBFUSCATED_LAYERS = 4
