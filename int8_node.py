import os
import traceback
import folder_paths

DEFAULT_KIMODO_CACHE = os.path.join(folder_paths.models_dir, "kimodo")
os.makedirs(DEFAULT_KIMODO_CACHE, exist_ok=True)
os.environ["HF_HUB_CACHE"] = DEFAULT_KIMODO_CACHE

import huggingface_hub.constants
huggingface_hub.constants.HF_HUB_CACHE = DEFAULT_KIMODO_CACHE

import torch
import numpy as np

from .nodes import KimodoMotionData

try:
    import sdnq  # noqa: F401 - required to register dynamic INT8 weights
    from diffusers import ModularPipelineBlocks
    SDNQ_AVAILABLE = True
except ImportError as e:
    SDNQ_AVAILABLE = False
    _IMPORT_ERR = e


class KimodoLoadModelINT8:
    """
    Loads OzzyGT's SDNQ Dynamic INT8 quantized Kimodo SOMA RP v1.2 pipeline
    using ModularPipelineBlocks (~8.2 GB VRAM instead of ~17 GB).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "components_repo": (
                    [
                        "OzzyGT/Kimodo_SOMA_RP_v1_2_sdnq_dynamic_8bit",
                        "OzzyGT/Kimodo_SOMA_RP_v1_2_sdnq_dynamic_4bit",
                    ],
                    {"default": "OzzyGT/Kimodo_SOMA_RP_v1_2_sdnq_dynamic_8bit"},
                ),
                "blocks_repo": (
                    "STRING",
                    {"default": "OzzyGT/Kimodo_SOMA_Modular"},
                ),
                "device": (["cuda", "cpu", "mps"], {"default": "cuda"}),
            },
            "optional": {
                "local_cache_dir": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional local directory to cache HuggingFace downloads. Leave blank for default HF cache.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("KIMODO_INT8_PIPE",)
    RETURN_NAMES = ("kimodo_int8_pipe",)
    FUNCTION = "load_model"
    CATEGORY = "Kimodo/INT8"

    def load_model(self, components_repo, blocks_repo, device="cuda", local_cache_dir="", **kwargs):
        if not SDNQ_AVAILABLE:
            raise RuntimeError(
                f"SDNQ / Diffusers dependencies missing ({_IMPORT_ERR}). "
                "Install with: pip install diffusers>=0.41.0 transformers>=5.20.2 peft>=0.21.2 accelerate>=1.15 safetensors>=0.8 sdnq>=0.2.8"
            )

        cache_kwargs = {}
        if local_cache_dir and local_cache_dir.strip():
            clean_cache = local_cache_dir.strip()
            os.makedirs(clean_cache, exist_ok=True)
            os.environ["HF_HUB_CACHE"] = clean_cache
            huggingface_hub.constants.HF_HUB_CACHE = clean_cache
            cache_kwargs["cache_dir"] = clean_cache
            #os.makedirs(local_cache_dir.strip(), exist_ok=True)
            #cache_kwargs["cache_dir"] = local_cache_dir.strip()

        print(f"[Kimodo-INT8] Loading ModularPipelineBlocks from {blocks_repo} with {components_repo}...")
        blocks = ModularPipelineBlocks.from_pretrained(
            blocks_repo,
            trust_remote_code=True,
            components_repo=components_repo,
            trust_components_code=True,
            **cache_kwargs,
        )

        pipe = blocks.init_pipeline()
        pipe.load_components(
            dtype={"text_encoder": torch.bfloat16, "default": torch.float32},
            **cache_kwargs,
        )
        pipe.to(device)

        print(f"[Kimodo-INT8] Loaded {components_repo} onto {device}.")
        return ({"pipe": pipe, "device": device, "repo": components_repo},)


class _KimodoMotionCompat:
    """Wrapper matching ComfyUI-Kimodo-Enhanced's KimodoMotion interface."""

    def __init__(self, output_dict, skeleton_type="SOMA", fps=30, num_frames=150, prompt=""):
        self.output_dict = output_dict
        self.skeleton_type = skeleton_type
        self.fps = fps
        self.num_frames = num_frames
        self.prompt = prompt

    def __getitem__(self, key):
        return self.output_dict[key]

    def get(self, key, default=None):
        return self.output_dict.get(key, default)

    def keys(self):
        return self.output_dict.keys()


class KimodoSamplerINT8:
    """
    Generates 3D SOMA77 human motion from text using the SDNQ INT8 pipeline
    and outputs data compatible with ComfyUI-Kimodo-Enhanced export/preview nodes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "kimodo_int8_pipe": ("KIMODO_INT8_PIPE",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A person walks forward at a steady pace, stops, and waves hello.",
                    },
                ),
                "duration": (
                    "FLOAT",
                    {"default": 5.0, "min": 0.5, "max": 30.0, "step": 0.1},
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "diffusion_steps": ("INT", {"default": 100, "min": 1, "max": 500, "step": 1}),
                "fps": ("INT", {"default": 30, "min": 15, "max": 60, "step": 1}),
            },
            "optional": {
                "save_npz_name": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional filename (without .npz) to save directly to ComfyUI output folder.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("KIMODO_MOTION", "STRING")
    RETURN_NAMES = ("motion", "npz_path")
    FUNCTION = "generate"
    CATEGORY = "Kimodo/INT8"

    def generate(
        self,
        kimodo_int8_pipe,
        prompt,
        duration=5.0,
        seed=42,
        diffusion_steps=100,
        fps=30,
        save_npz_name="",
        **kwargs,
    ):
        pipe = kimodo_int8_pipe["pipe"]
        num_frames = max(1, int(round(duration * fps)))

        # Support multi-prompt segments separated by periods if desired, or pass full prompt
        print(f"[Kimodo-INT8] Generating {num_frames} frames ({duration}s @ {fps}fps), seed={seed}, steps={diffusion_steps}...")
        raw_motion = pipe(
            prompt=prompt,
            num_frames=num_frames,
            seed=seed,
            num_inference_steps=diffusion_steps,
            output="motion",
        )

        # Keep batch dim [1, T, ...] as expected by KimodoMotionData
        motion_dict = {}
        motion_np_unbatched = {}
        for key, value in raw_motion.items():
            if isinstance(value, torch.Tensor):
                arr = value.detach().cpu().numpy()
            else:
                arr = np.asarray(value)
            if arr.ndim == 2 or (key in ("posed_joints", "global_rot_mats", "root_positions", "foot_contacts", "global_root_heading") and arr.ndim in (1, 2, 3)):
                # Ensure leading batch dimension B=1
                if (key == "posed_joints" and arr.ndim == 3) or \
                   (key == "global_rot_mats" and arr.ndim == 4) or \
                   (key in ("root_positions", "foot_contacts") and arr.ndim == 2) or \
                   (key == "global_root_heading" and arr.ndim == 1):
                    arr = arr[None, ...]
            motion_dict[key] = arr
            motion_np_unbatched[key] = arr[0] if arr.ndim > 1 else arr

        # Load official SOMA skeleton metadata so Preview3D, PostProcess, GLB, and FBX work natively
        from kimodo.skeleton import SOMASkeleton30, SOMASkeleton77
        num_joints = motion_dict["posed_joints"].shape[2]
        skeleton = SOMASkeleton77() if num_joints == 77 else SOMASkeleton30()

        raw_names = getattr(skeleton, "joint_names", None)
        if raw_names is None:
            raw_names = getattr(skeleton, "bone_order_names", None)
        joint_names = list(raw_names) if raw_names is not None else [f"joint_{i}" for i in range(num_joints)]

        raw_parents = getattr(skeleton, "joint_parents", None)
        if raw_parents is None:
            raw_parents = getattr(skeleton, "parents", None)
        joint_parents = raw_parents.tolist() if hasattr(raw_parents, "tolist") else list(raw_parents)

        raw_neutral = getattr(skeleton, "neutral_joints", None)
        if raw_neutral is None:
            raw_neutral = getattr(skeleton, "neutral_joints_pos", None)
        if hasattr(raw_neutral, "detach"):
            raw_neutral = raw_neutral.detach().cpu().numpy()
        neutral_joints = np.asarray(raw_neutral)

        motion_obj = KimodoMotionData(
            output_dict=motion_dict,
            model_name=kimodo_int8_pipe["repo"],
            skeleton_name="SOMA",
            fps=fps,
            texts=[prompt],
            num_frames=num_frames,
            num_samples=1,
            joint_parents=joint_parents,
            joint_names=joint_names,
            neutral_joints=neutral_joints,
            skeleton=skeleton,
            constraint_lst=None,
        )

        npz_path = ""
        if save_npz_name and save_npz_name.strip():
            out_dir = folder_paths.get_output_directory()
            clean_name = save_npz_name.strip()
            if not clean_name.endswith(".npz"):
                clean_name += ".npz"
            npz_path = os.path.join(out_dir, clean_name)
            np.savez_compressed(npz_path, **motion_np_unbatched)
            print(f"[Kimodo-INT8] Saved motion NPZ to {npz_path}")

        #return (motion_data, npz_path)
        return (motion_obj, npz_path)


NODE_CLASS_MAPPINGS = {
    "KimodoLoadModelINT8": KimodoLoadModelINT8,
    "KimodoSamplerINT8": KimodoSamplerINT8,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KimodoLoadModelINT8": "Kimodo Load Model (SDNQ INT8)",
    "KimodoSamplerINT8": "Kimodo Sampler (SDNQ INT8)",
}
