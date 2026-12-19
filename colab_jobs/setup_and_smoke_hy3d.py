import os
import subprocess
import sys
import sysconfig
from pathlib import Path


def run(*args, **kw):
    subprocess.run(args, check=True, **kw)


os.environ.update(MAX_JOBS="2", TORCH_CUDA_ARCH_LIST="7.5;8.0;8.9;9.0")
run("nvidia-smi")
run("git", "init", "hy")
os.chdir("hy")
run(
    "git",
    "fetch",
    "--depth",
    "1",
    "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git",
    "82920d643c0dc2f7bfd7255f45f62d386edfe60c",
)
run("git", "checkout", "--detach", "FETCH_HEAD")
run("git", "rev-parse", "HEAD")
pip = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation"]
run(*pip, "ninja", "pybind11", "setuptools<81", "wheel")
run(
    *pip,
    *[
        "transformers==4.51.3",
        "diffusers==0.33.1",
        "huggingface-hub<1",
        "peft==0.15.2",
        "accelerate",
        "bitsandbytes>=0.45.3",
        "pytorch-lightning==2.5.1",
        "trimesh>=4.6",
        "networkx",
        "jsonschema",
        "matplotlib",
        "scipy",
        "omegaconf",
        "configargparse",
        "timm",
        "torchdiffeq",
        "pygltflib",
        "xatlas",
        "pymeshlab",
        "open3d",
        "pythreejs",
        "einops",
    ],
)
run(*pip, "fast-simplification", "scikit-image")
if "--p3plus" in sys.argv:
    # Colab ships OpenCV, numpy and torch. A second OpenCV wheel can replace
    # its numpy ABI. Install only the missing CPU session dependencies.
    from importlib.metadata import version

    pins = [f"{name}=={version(name)}" for name in ("numpy", "scipy", "trimesh")]
    run(*pip, "onnxruntime", "pymatting", "pooch", *pins)
    run(*pip, "--no-deps", "rembg==2.0.67")
    run(
        sys.executable,
        "-c",
        "import cv2, numpy, onnxruntime, rembg, torch, trimesh; "
        "print('Matting ready', numpy.__version__, torch.__version__, trimesh.__version__, "
        "onnxruntime.__version__, flush=True)",
    )


# Keep paint within the project's model allowlist. Resize directly to render
# resolution in textureGenPipeline, and disable optional external conditioning.
def replace_once(file, before, after):
    path = Path("hy3dpaint") / file
    source = path.read_text()
    if source.count(before) != 1:
        raise RuntimeError(f"Unexpected upstream paint code in {file}")
    path.write_text(source.replace(before, after))


replace_once(
    "textureGenPipeline.py",
    "from utils.image_super_utils import imageSuperNet",
    """def imageSuperNet(config):
    size = (config.render_size, config.render_size)
    return lambda image: image.resize(size, Image.Resampling.BICUBIC)""",
)
# Blender conversion is disabled. Keep the OBJ helpers importable on Colab
# Python versions without a compatible bpy wheel.
replace_once(
    "DifferentiableRenderer/mesh_utils.py",
    "import bpy",
    "try:\n    import bpy\nexcept ImportError:\n    bpy = None",
)
replace_once(
    "utils/multiview_utils.py",
    "self.pipeline = pipeline.to(self.device)",
    """if torch.cuda.get_device_properties(0).total_memory < 24 * 2**30:
            pipeline.enable_model_cpu_offload()
            pipeline.vae.enable_slicing()
            self.pipeline = pipeline
        else:
            self.pipeline = pipeline.to(self.device)
        for module in pipeline.unet.modules():
            if hasattr(module, 'use_dino'):
                module.use_dino = False""",
)
replace_once(
    "hunyuanpaintpbr/pipeline.py",
    "device=self.vae.device",
    "device=self._execution_device",
)
replace_once(
    "../hy3dshape/hy3dshape/pipelines.py",
    "torch.load(ckpt_path, map_location='cpu', weights_only=True)",
    "torch.load(ckpt_path, map_location='cpu', weights_only=True, mmap=True)",
)
# These parameters are read directly, before Accelerate's UNet forward hook.
replace_once(
    "hunyuanpaintpbr/pipeline.py",
    'getattr(self.unet, f"learned_text_clip_{token}").unsqueeze',
    'getattr(self.unet, f"learned_text_clip_{token}").to(self._execution_device).unsqueeze',
)
# Materializing the entire DiT next to its checkpoint can exhaust Colab host RAM.
# DiT uses a strict state dict. Keep ordinary buffers for the non-strict VAE.
shape_source = "../hy3dshape/hy3dshape/pipelines.py"
replace_once(
    shape_source,
    "model = instantiate_from_config(config['model'])",
    "with torch.device('meta'):\n            model = instantiate_from_config(config['model'])",
)
for target, suffix in (("model", ""), ("vae", ", strict=False"), ("conditioner", "")):
    call = f"{target}.load_state_dict(ckpt['{target}']{suffix}"
    replace_once(shape_source, call + ")", call + ", assign=True)")
for folder, cmd in [
    ("custom_rasterizer", [*pip, "."]),
    (
        "DifferentiableRenderer",
        [
            "c++",
            "-O3",
            "-Wall",
            "-shared",
            "-std=c++17",
            "-fPIC",
            *subprocess.check_output(
                [sys.executable, "-m", "pybind11", "--includes"], text=True
            ).split(),
            "mesh_inpaint_processor.cpp",
            "-o",
            "mesh_inpaint_processor" + sysconfig.get_config_var("EXT_SUFFIX"),
        ],
    ),
]:
    for attempt in range(2):
        res = subprocess.run(
            cmd,
            check=False,
            cwd="hy3dpaint/" + folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not res.returncode:
            break
        print(res.stdout, flush=True)
        os.environ["MAX_JOBS"] = "1"
    else:
        Path("compile_error.txt").write_text(folder + " failed twice: " + res.stdout)
        if "--p3plus" in sys.argv:
            raise RuntimeError("Native Hunyuan3D Paint is required for this suite")
        break
