import logging
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import torch
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent.parent
OVI_ROOT = REPO_ROOT / "Ovi"
DEFAULT_OVI_CONFIG = OVI_ROOT / "ovi" / "configs" / "inference" / "inference_fusion.yaml"
DEFAULT_AVATAR_IMAGE = "/mnt/data/yyh/Digital_Human_Demo/taylor.png"


class OviDigitalHumanRunner:
    def __init__(
        self,
        enabled: bool = False,
        config_file: Optional[str] = None,
        ckpt_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        model_name: Optional[str] = None,
        cpu_offload: bool = False,
    ) -> None:
        self.enabled = enabled
        self.config_file = Path(config_file).expanduser() if config_file else DEFAULT_OVI_CONFIG
        self.ckpt_dir = self._resolve_ckpt_dir(ckpt_dir)
        self.output_dir = Path(output_dir).expanduser() if output_dir else REPO_ROOT / "outputs" / "digital_human"
        self.model_name = model_name
        self.cpu_offload = cpu_offload

        self._lock = threading.Lock()
        self._engine = None
        self._save_video = None
        self._config = None
        self._generation_index = 0

    def _resolve_ckpt_dir(self, ckpt_dir: Optional[str]) -> Path:
        candidates = []
        if ckpt_dir:
            candidates.append(Path(ckpt_dir).expanduser())
        candidates.extend([REPO_ROOT / "ckpts", OVI_ROOT / "ckpts"])

        for candidate in candidates:
            if (candidate / "Ovi").exists():
                return candidate

        return candidates[0]

    def _load_engine(self) -> None:
        if not self.enabled or self._engine is not None:
            return

        with self._lock:
            if self._engine is not None:
                return

            if str(OVI_ROOT) not in sys.path:
                sys.path.insert(0, str(OVI_ROOT))

            current_cwd = os.getcwd()
            try:
                os.chdir(OVI_ROOT)
                from ovi.ovi_fusion_engine import OviFusionEngine
                from ovi.utils.io_utils import save_video
            finally:
                os.chdir(current_cwd)

            config = OmegaConf.load(self.config_file)
            config.ckpt_dir = str(self.ckpt_dir)
            config.output_dir = str(self.output_dir)
            config.mode = "i2v"
            config.sp_size = 1
            if self.model_name:
                config.model_name = self.model_name
            if self.cpu_offload:
                config.cpu_offload = True

            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._config = config
            self._engine = OviFusionEngine(config=config, device=0, target_dtype=torch.bfloat16)
            self._save_video = save_video

    def _next_seed(self) -> int:
        base_seed = int(self._config.get("seed", 103))
        seed = base_seed + self._generation_index
        self._generation_index += 1
        return seed

    def _extract_first_frame(self, video_path: str) -> Optional[str]:
        cap = cv2.VideoCapture(video_path)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None

        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        if not cv2.imwrite(tmp.name, frame):
            return None
        return tmp.name

    def _normalize_speech(self, text: str) -> str:
        text = re.sub(r"<[^>]+>", " ", text or "")
        text = re.sub(r"\s+", " ", text).strip()
        return text[:220]

    def build_prompt(self, response_text: str, has_reference_image: bool) -> str:
        speech_text = self._normalize_speech(response_text)
        if has_reference_image:
            visual_prompt = (
                "Animate the same woman from the reference image as a front-facing digital human assistant. "
                "Preserve her identity, hairstyle, outfit, and overall appearance. Use subtle head motion, "
                "stable framing, natural lip sync, and a calm conversational delivery."
            )
        else:
            visual_prompt = (
                "A front-facing adult woman digital human assistant speaks naturally to the camera. "
                "Medium close-up, stable framing, realistic facial motion, and natural lip sync."
            )

        return f"{visual_prompt}\n<S>{speech_text}<E>\nAudio: clear natural speech, soft room tone"

    def generate(
        self,
        response_text: str,
        image_path: Optional[str] = None,
        video_path: Optional[str] = None,
    ) -> Tuple[Optional[str], str]:
        if not self.enabled:
            return None, "Ovi 渲染未启用。"

        try:
            self._load_engine()
        except Exception as exc:
            logging.exception("Failed to initialize Ovi.")
            return None, f"Ovi 初始化失败：{exc}"

        # reference_image_path = image_path
        # used_video_frame = False
        # if reference_image_path is None and video_path:
        #     reference_image_path = self._extract_first_frame(video_path)
        #     used_video_frame = reference_image_path is not None
        reference_image_path = str(DEFAULT_AVATAR_IMAGE) if DEFAULT_AVATAR_IMAGE else None
        if reference_image_path is None:
            return None, "固定女性数字人头像不存在，无法渲染 Ovi 输出。"


        prompt = self.build_prompt(
            response_text=response_text,
            has_reference_image=reference_image_path is not None,
        )

        generate_kwargs = dict(
            text_prompt=prompt,
            image_path=reference_image_path,
            seed=self._next_seed(),
            solver_name=self._config.get("solver_name", "unipc"),
            sample_steps=int(self._config.get("sample_steps", 50)),
            shift=float(self._config.get("shift", 5.0)),
            video_guidance_scale=float(self._config.get("video_guidance_scale", 4.0)),
            audio_guidance_scale=float(self._config.get("audio_guidance_scale", 3.0)),
            slg_layer=int(self._config.get("slg_layer", 11)),
            video_negative_prompt=self._config.get("video_negative_prompt", ""),
            audio_negative_prompt=self._config.get("audio_negative_prompt", ""),
        )

        if reference_image_path is None:
            generate_kwargs["video_frame_height_width"] = list(
                self._config.get("video_frame_height_width", [704, 1280])
            )

        try:
            generated_video, generated_audio, _ = self._engine.generate(**generate_kwargs)
            output_path = self.output_dir / f"digital_human_{int(time.time())}_{generate_kwargs['seed']}.mp4"
            self._save_video(
                str(output_path),
                generated_video,
                generated_audio,
                fps=24,
                sample_rate=16000,
            )
        except Exception as exc:
            logging.exception("Failed to render Ovi output.")
            return None, f"Ovi 生成失败：{exc}"

        # if used_video_frame:
        #     status = "已基于输入视频首帧和 Qwen 回答生成数字人音视频。"
        # elif reference_image_path is not None:
        #     status = "已基于输入图像和 Qwen 回答生成数字人音视频。"
        # else:
        #     status = "已基于 Qwen 回答生成数字人音视频。当前 Ovi 未直接使用原始音频作为条件。"
        status = "已基于 Qwen 回答生成数字人音视频。"

        return str(output_path), status
