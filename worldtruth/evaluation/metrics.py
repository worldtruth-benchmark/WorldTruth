"""PyIQA image metrics and model-based video metrics."""

from dataclasses import dataclass


def psnr(reference, prediction):
    """Average per-frame PSNR over aligned 8-bit RGB frames."""
    from pyiqa.archs.psnr_arch import PSNR

    return _mean_frame_score(PSNR(test_y_channel=False), reference, prediction)


def ssim(reference, prediction):
    """Average luminance SSIM using the valid region of an 11-pixel window."""
    if min(reference.shape[1:3]) < 11:
        raise ValueError("SSIM requires frames at least 11 × 11 pixels")
    from pyiqa.archs.ssim_arch import SSIM

    return _mean_frame_score(SSIM(), reference, prediction)


def _mean_frame_score(metric, reference, prediction):
    import torch

    def video_tensor(frames):
        return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)

    scores = []
    batch_size = 16
    with torch.inference_mode():
        for start in range(0, len(reference), batch_size):
            batch = slice(start, start + batch_size)
            reference_frames = video_tensor(reference[batch])
            predicted_frames = video_tensor(prediction[batch])
            scores.append(metric(predicted_frames, reference_frames))
    return torch.cat(scores).mean().item()


DEFAULT_JEPA = "facebook/vjepa2-vitl-fpc64-256"


@dataclass(frozen=True)
class LearnedMetricOptions:
    device: str | None = None
    jepa: str = DEFAULT_JEPA
    dino_repo: str | None = None
    dino_weights: str | None = None
    amt_config: str | None = None
    amt_weights: str | None = None


class LearnedMetrics:
    """Load only the model backends needed for the selected metrics."""

    def __init__(self, options, selected):
        if not {"JEPA", "SC", "MS"}.intersection(selected):
            return
        import torch

        self.torch = torch
        self.device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if "JEPA" in selected:
            from transformers import AutoModel, AutoVideoProcessor

            self.processor = AutoVideoProcessor.from_pretrained(options.jepa)
            self.jepa = AutoModel.from_pretrained(options.jepa).to(self.device).eval()
        if "SC" in selected:
            self.dino = torch.hub.load(options.dino_repo, "dino_vitb16", source="local", pretrained=False)
            self.dino.load_state_dict(torch.load(options.dino_weights, map_location="cpu", weights_only=True))
            self.dino.to(self.device).eval()
        if "MS" in selected:
            from vbench.motion_smoothness import MotionSmoothness

            self.motion = MotionSmoothness(options.amt_config, options.amt_weights, self.device)

    def jepa_similarity(self, reference, prediction):
        torch = self.torch
        clip_length = self.jepa.config.frames_per_clip
        tubelet_size = self.jepa.config.tubelet_size
        if clip_length < tubelet_size or clip_length % tubelet_size:
            raise ValueError("Invalid V-JEPA 2 clip and tubelet sizes")
        weighted_similarity = 0.0
        with torch.inference_mode():
            for start in range(0, len(reference), clip_length):
                frame_count = min(clip_length, len(reference) - start)
                clip = slice(start, start + frame_count)
                reference_features = self._jepa_clip_features(reference[clip], tubelet_size)
                predicted_features = self._jepa_clip_features(prediction[clip], tubelet_size)
                cosine = torch.nn.functional.cosine_similarity(reference_features, predicted_features)
                weighted_similarity += (1 + cosine.clamp(-1, 1).item()) / 2 * frame_count
        return weighted_similarity / len(reference)

    def _jepa_clip_features(self, frames, tubelet_size):
        torch = self.torch
        clip = torch.from_numpy(frames).permute(0, 3, 1, 2)
        padding = (-len(clip)) % tubelet_size
        if padding:
            clip = torch.cat((clip, clip[-1:].expand(padding, -1, -1, -1)))
        inputs = self.processor(clip, return_tensors="pt", do_sample_frames=False)
        features = self.jepa.get_vision_features(**inputs.to(self.device))
        return features.mean(dim=1).float()

    def subject_consistency(self, prediction):
        from vbench.subject_consistency import subject_consistency

        return float(subject_consistency(self.dino, [str(prediction)], self.device, False)[0])

    def motion_smoothness(self, prediction):
        from vbench.motion_smoothness import motion_smoothness

        return float(motion_smoothness(self.motion, [str(prediction)])[0])
