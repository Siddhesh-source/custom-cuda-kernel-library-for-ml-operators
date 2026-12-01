import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roofline import intensity


def test_intensity():
    assert intensity(.5, 250) == pytest.approx(2)
    with pytest.raises(ValueError):
        intensity(1, 0)
