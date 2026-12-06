import pytest

from ltx_trainer.timestep_samplers import ShiftedLogitNormalTimestepSampler


@pytest.mark.parametrize("seq_length", [4096, 4097, 8192, 93060])
def test_shift_is_bounded_at_max_tokens(seq_length: int) -> None:
    shift = ShiftedLogitNormalTimestepSampler._get_shift_for_sequence_length(seq_length)
    assert shift == pytest.approx(2.05)