"""Step 0 checks: the project structure is in place and the protocol facts are entered correctly."""
from pemwe import config


def test_folders_exist():
    assert config.RAW_DIR.is_dir()
    assert config.PROCESSED_DIR.is_dir()


def test_current_steps_match_protocol():
    steps = config.I_SET
    assert len(steps) == 30
    assert steps[0] == 0.01 and steps[-1] == 3.0
    assert all(a < b for a, b in zip(steps, steps[1:]))  # strictly increasing


def test_clean_window():
    assert config.T_CLEAN_MAX_H == 13_600
