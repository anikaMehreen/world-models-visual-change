"""Sizes and seeds shared by every part of the code.

The model sizes follow the CarRacing setup of World Models (Ha & Schmidhuber, 2018).
"""

# frames
OBS_SIZE = 96          # CarRacing observation: 96 x 96 x 3
CROP_ROWS = 84         # the bottom 12 rows (dashboard) are removed
FRAME_SIZE = 64        # V sees 64 x 64 x 3 frames

# V, M, C
Z_SIZE = 32            # latent z
ACTION_SIZE = 3        # steering, gas, brake
RNN_SIZE = 256         # hidden state h of M
NUM_MIXTURES = 5       # Gaussians per latent number in M's output

# games
MAX_STEPS = 1000
BASE_GAME = "CarRacing-v3"
CHANGED_GAMES = ["CarRacingColor-v3", "CarRacingBar-v3", "CarRacingBlob-v3"]   # Tang et al. (2020)
ALL_GAMES = [BASE_GAME] + CHANGED_GAMES

# tracks (seeds); the three ranges never overlap
COLLECT_SEED = 20_261_018    # recorded games used to train V and M
CHECK_SEED = 1_000_000       # tracks used to pick the best controller during CMA-ES
TEST_SEED = 2_000_000        # the 100 test tracks reported in the results


def controller_input_size(inputs: str) -> int:
    """'zh' = [z, h] (the paper's controller), 'z' = z only."""
    assert inputs in ("zh", "z"), inputs
    return Z_SIZE + (RNN_SIZE if inputs == "zh" else 0)


def controller_param_count(inputs: str) -> int:
    """Linear controller: weight [input, 3] + bias [3]. 867 for 'zh', 99 for 'z'."""
    return controller_input_size(inputs) * ACTION_SIZE + ACTION_SIZE
