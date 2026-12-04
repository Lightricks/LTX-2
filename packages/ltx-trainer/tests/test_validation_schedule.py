from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn

from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.model.transformer.modality import Modality
from ltx_core.types import VIDEO_SCALE_FACTORS
from ltx_trainer.progress import SamplingContext
from ltx_trainer.validation.config import ValidationConfig, ValidationSample
from ltx_trainer.validation.runner import (
    CachedConditionMedia,
    CachedPromptEmbeddings,
    CachedSampleMedia,
    ValidationRunner,
)


class ZeroVelocity(nn.Linear):
    num_blocks = 1

    def forward(
        self, video: Modality | None, audio: Modality | None, _perturbations: BatchedPerturbationConfig | None
    ) -> tuple[Tensor | None, Tensor | None]:
        return (
            torch.zeros_like(video.latent) if video is not None else None,
            torch.zeros_like(audio.latent) if audio is not None else None,
        )


@pytest.mark.parametrize(
    ("mode", "dims", "steps", "tokens"),
    [
        ("video", None, 30, 6630),
        ("video", (960, 544, 89), 30, 6120),
        ("reference", (128, 128, 17), 30, 48),
        ("audio", None, 30, 4096),
        ("frozen_video", (128, 128, 17), 30, 4096),
        ("video", (128, 128, 17), 1, None),
    ],
)
def test_validation_schedule(mode: str, dims: tuple[int, int, int] | None, steps: int, tokens: int | None) -> None:
    device = torch.device("cpu")
    runner = ValidationRunner.__new__(ValidationRunner)
    runner._config = ValidationConfig(
        generate_video=mode in ("video", "reference"),
        generate_audio=mode in ("audio", "frozen_video"),
        inference_steps=steps,
        video_cfg_scale=1.0,
        audio_cfg_scale=1.0,
        video_stg_scale=0.0,
        audio_stg_scale=0.0,
        video_modality_guidance_scale=1.0,
        audio_modality_guidance_scale=1.0,
    )
    runner._video_scale_factors = VIDEO_SCALE_FACTORS
    runner._video_patchifier = VideoLatentPatchifier(1)
    runner._audio_patchifier = AudioPatchifier(1)
    recorded: list[Tensor] = []
    original_execute = LTX2Scheduler.execute

    def record_schedule(scheduler: LTX2Scheduler, *args, **kwargs) -> Tensor:
        sigmas = original_execute(scheduler, *args, **kwargs)
        recorded.append(sigmas)
        return sigmas

    conditions, media = [], CachedSampleMedia()
    if mode in ("reference", "frozen_video"):
        conditions = [{"type": "reference" if mode == "reference" else "video_to_audio", "video": "synthetic.mp4"}]
        frames = 1 if mode == "reference" else 3
        media.conditions[0] = CachedConditionMedia(torch.zeros(1, 128, frames, 4, 4))
    embeds = torch.zeros(1, 2, 4)
    sample = ValidationSample(prompt="synthetic", video_dims=dims, conditions=conditions)
    context = SamplingContext(None, None, num_prompts=1, num_steps=steps)

    with (
        patch.object(LTX2Scheduler, "execute", record_schedule),
        patch.object(runner, "_decode_video", lambda state, _device, **_kwargs: state.latent.float()),
        patch.object(runner, "_decode_audio", lambda state, _device: state.latent.float()),
    ):
        output = runner._generate_sample(
            sample, CachedPromptEmbeddings(embeds, embeds), media, ZeroVelocity(1, 1), device, context
        )
    assert all(tensor is None or torch.isfinite(tensor).all() for tensor in output)
    if tokens is None:
        assert not recorded
    else:
        assert len(recorded) == 1
        torch.testing.assert_close(
            recorded[0], original_execute(LTX2Scheduler(), steps, default_number_of_tokens=tokens)
        )
