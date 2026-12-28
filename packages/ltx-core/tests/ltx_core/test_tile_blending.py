import pytest
import torch

from ltx_core.tiling import create_tiles, identity_mapping_operation, split_by_count


@pytest.mark.parametrize("width", [24, 16, 10])
def test_overlapping_tiles_preserve_constant_predictions(width: int) -> None:
    # These widths give two-, three- and four-way overlaps in the eight-worker layout.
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
