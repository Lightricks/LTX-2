import pytest
import torch

from ltx_core.tiling import create_tiles, identity_mapping_operation, split_by_count


@pytest.mark.parametrize("width", [16, 24])
def test_overlapping_tiles_preserve_constant_predictions(width: int) -> None:
    # The eight-worker layout has triple overlaps at width 16 and only pairwise overlaps at 24.
    shape = torch.Size([28, width])
    tiles = create_tiles(
        shape,
        splitters=[split_by_count(2, overlap=5), split_by_count(4, overlap=5)],
        mappers=[identity_mapping_operation, identity_mapping_operation],
    )
    blended = torch.zeros(shape)
    for tile in tiles:
        blended[tile.out_coords] += tile.blend_mask

    torch.testing.assert_close(blended, torch.ones(shape))
