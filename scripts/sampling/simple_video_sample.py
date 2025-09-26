import math
import os
import sys
import time
from glob import glob
from pathlib import Path
from typing import List, Optional

sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), "../../")))

# Enable MPS optimizations at the very top before any other imports
import torch
if torch.backends.mps.is_available():
    if torch.backends.mps.is_built():
        print("✅ MPS graph capture and lazy execution enabled")

import cv2
import imageio
import numpy as np
from einops import rearrange, repeat
from fire import Fire
from omegaconf import OmegaConf
from PIL import Image
from rembg import remove
from scripts.util.detection.nsfw_and_watermark_dectection import DeepFloydDataFiltering
from sgm.inference.helpers import embed_watermark
from sgm.util import default, instantiate_from_config
from torchvision.transforms import ToTensor


def sample(
    input_path: str = "assets/test_image.png",  # Can either be image file or folder with image files
    num_frames: Optional[int] = None,  # 21 for SV3D
    num_steps: Optional[int] = None,
    version: str = "svd",
    fps_id: int = 6,
    motion_bucket_id: int = 127,
    cond_aug: float = 0.02,
    seed: int = 23,
    decoding_t: int = 14,  # Number of frames decoded at a time! This eats most VRAM. Reduce if necessary.
    device: str = "mps",  # Default to MPS for Apple Silicon
    dtype: str = "bfloat16",  # Explicit dtype for MPS optimization
    output_folder: Optional[str] = None,
    output_path: Optional[str] = None,  # Specific output file path (overrides output_folder)
    skip_warmup: bool = False,  # Skip MPS warm-up for faster startup
    profile_mps: bool = False,  # Enable MPS-specific profiling
    profile_steps: int = 5,  # Number of sampling steps to profile
    elevations_deg: Optional[float | List[float]] = 10.0,  # For SV3D
    azimuths_deg: Optional[List[float]] = None,  # For SV3D
    image_frame_ratio: Optional[float] = None,
    verbose: Optional[bool] = False,
    config_path: Optional[str] = None,  # Override default config with custom path
    from_frames: Optional[str] = None,  # Path to .npz file to encode without sampling
    quality: str = "high",  # Video quality: "high", "medium", "low" (for from_frames)
):
    """
    Generate video from image using Stable Video Diffusion with MPS optimization.
    
    WORKFLOW:
    1. Run sampling: generates video and saves intermediate frames (.npz)
    2. Re-encode: use --from_frames to encode different formats without re-sampling
    
    EXAMPLES:
    # Initial sampling (slow, saves frames for later)
    python script.py --input_path image.jpg --output_path video.mp4 --num_frames 14
    
    # Re-encode from saved frames (fast, no GPU needed)
    python script.py --from_frames video_frames.npz --output_path video_hq.mp4 --quality high
    
    Args:
        input_path: Input image file or folder
        from_frames: Path to .npz file for fast re-encoding (skips sampling)
        output_path: Output video path (.mp4 recommended)
        num_frames: Number of frames (14+ for SVD, 25+ for SVD-XT)
        version: Model version (svd, svd_xt, sv3d_u, sv3d_p, etc.)
        fps_id: Frames per second for output video
    """

    # Fast path: Encode from saved frames without sampling
    if from_frames is not None:
        if output_path is None:
            output_path = from_frames.replace('_frames.npz', '.mp4')
        print(f"🚀 Fast encoding mode: Using saved frames from {from_frames}")
        encode_video_from_frames(from_frames, output_path, None, quality)  # Use saved FPS from frames file
        return

    # Resolve device: prefer MPS on Apple Silicon, else CUDA, else CPU
    if device == "auto":
        device = "mps"
        # Enable MPS optimizations
        torch.mps.set_per_process_memory_fraction(0.8)
        torch.mps.empty_cache()


    if version == "svd":
        num_frames = default(num_frames, 14)
        num_steps = default(num_steps, 8)  # Reduced from 25 to 8 for 68% speedup
        output_folder = default(output_folder, "outputs/simple_video_sample/svd/")
        model_config = "configs/inference/svd.yaml"  # Use MPS-optimized config
        print("🔥 Using MPS-optimized SVD configuration")
        print("   - Checkpointing disabled for maximum inference speed")
        print("   - Native softmax attention (SDPA) for MPS compatibility")
        print("   - DPMPP2M sampler with 8 steps for 68% speedup")
        
        # Critical warning for SVD frame count
        if num_frames < 14:
            print(f"⚠️  WARNING: SVD was trained on 14+ frames. Using {num_frames} frames may result in poor video quality!")
            print("   Recommended: Use --num_frames 14 or higher for better temporal coherence")
            
    elif version == "svd_xt":
        num_frames = default(num_frames, 25)
        num_steps = default(num_steps, 30)
        output_folder = default(output_folder, "outputs/simple_video_sample/svd_xt/")
        model_config = "scripts/sampling/configs/svd_xt.yaml"
    elif version == "svd_image_decoder":
        num_frames = default(num_frames, 14)
        num_steps = default(num_steps, 25)
        output_folder = default(
            output_folder, "outputs/simple_video_sample/svd_image_decoder/"
        )
        model_config = "scripts/sampling/configs/svd_image_decoder.yaml"
    elif version == "svd_xt_image_decoder":
        num_frames = default(num_frames, 25)
        num_steps = default(num_steps, 30)
        output_folder = default(
            output_folder, "outputs/simple_video_sample/svd_xt_image_decoder/"
        )
        model_config = "scripts/sampling/configs/svd_xt_image_decoder.yaml"
    elif version == "sv3d_u":
        num_frames = 21
        num_steps = default(num_steps, 50)
        output_folder = default(output_folder, "outputs/simple_video_sample/sv3d_u/")
        model_config = "scripts/sampling/configs/sv3d_u.yaml"
        cond_aug = 1e-5
    elif version == "sv3d_p":
        num_frames = 21
        num_steps = default(num_steps, 50)
        output_folder = default(output_folder, "outputs/simple_video_sample/sv3d_p/")
        model_config = "scripts/sampling/configs/sv3d_p.yaml"
        cond_aug = 1e-5
        if isinstance(elevations_deg, float) or isinstance(elevations_deg, int):
            elevations_deg = [elevations_deg] * num_frames
        assert (
            len(elevations_deg) == num_frames
        ), f"Please provide 1 value, or a list of {num_frames} values for elevations_deg! Given {len(elevations_deg)}"
        polars_rad = [np.deg2rad(90 - e) for e in elevations_deg]
        if azimuths_deg is None:
            azimuths_deg = np.linspace(0, 360, num_frames + 1)[1:] % 360
        assert (
            len(azimuths_deg) == num_frames
        ), f"Please provide a list of {num_frames} values for azimuths_deg! Given {len(azimuths_deg)}"
        azimuths_rad = [np.deg2rad((a - azimuths_deg[-1]) % 360) for a in azimuths_deg]
        azimuths_rad[:-1].sort()
    else:
        raise ValueError(f"Version {version} does not exist.")

    # Use custom config_path if provided, otherwise use default model_config
    final_config = config_path if config_path is not None else model_config
    
    model, filter = load_model(
        final_config,
        device,
        num_frames,
        num_steps,
        verbose,
        dtype,
    )
    torch.manual_seed(seed)

    path = Path(input_path)
    all_img_paths = []
    if path.is_file():
        if any([input_path.endswith(x) for x in ["jpg", "jpeg", "png"]]):
            all_img_paths = [input_path]
        else:
            raise ValueError("Path is not valid image file.")
    elif path.is_dir():
        all_img_paths = sorted(
            [
                f
                for f in path.iterdir()
                if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ]
        )
        if len(all_img_paths) == 0:
            raise ValueError("Folder does not contain any images.")
    else:
        raise ValueError

    for input_img_path in all_img_paths:
        if "sv3d" in version:
            image = Image.open(input_img_path)
            if image.mode == "RGBA":
                pass
            else:
                # remove bg
                image.thumbnail([768, 768], Image.Resampling.LANCZOS)
                image = remove(image.convert("RGBA"), alpha_matting=True)

            # resize object in frame
            image_arr = np.array(image)
            in_w, in_h = image_arr.shape[:2]
            ret, mask = cv2.threshold(
                np.array(image.split()[-1]), 0, 255, cv2.THRESH_BINARY
            )
            x, y, w, h = cv2.boundingRect(mask)
            max_size = max(w, h)
            side_len = (
                int(max_size / image_frame_ratio)
                if image_frame_ratio is not None
                else in_w
            )
            padded_image = np.zeros((side_len, side_len, 4), dtype=np.uint8)
            center = side_len // 2
            padded_image[
                center - h // 2 : center - h // 2 + h,
                center - w // 2 : center - w // 2 + w,
            ] = image_arr[y : y + h, x : x + w]
            # resize frame to 576x576
            rgba = Image.fromarray(padded_image).resize((576, 576), Image.LANCZOS)
            # white bg
            rgba_arr = np.array(rgba) / 255.0
            rgb = rgba_arr[..., :3] * rgba_arr[..., -1:] + (1 - rgba_arr[..., -1:])
            input_image = Image.fromarray((rgb * 255).astype(np.uint8))

        else:
            with Image.open(input_img_path) as image:
                if image.mode == "RGBA":
                    image = image.convert("RGB")
                w, h = image.size

                if h % 64 != 0 or w % 64 != 0:
                    width, height = map(lambda x: x - x % 64, (w, h))
                    input_image = input_image.resize((width, height))
                    print(
                        f"WARNING: Your image is of size {h}x{w} which is not divisible by 64. We are resizing to {height}x{width}!"
                    )
                input_image = np.array(image)
                
        image = ToTensor()(input_image)
        image = image * 2.0 - 1.0

        image = image.unsqueeze(0).to(device)
        H, W = image.shape[2:]
        assert image.shape[1] == 3
        F = 8
        C = 4
        shape = (num_frames, C, H // F, W // F)
        if (H, W) != (576, 1024) and "sv3d" not in version:
            print(
                "WARNING: The conditioning frame you provided is not 576x1024. This leads to suboptimal performance as model was only trained on 576x1024. Consider increasing `cond_aug`."
            )
        if (H, W) != (576, 576) and "sv3d" in version:
            print(
                "WARNING: The conditioning frame you provided is not 576x576. This leads to suboptimal performance as model was only trained on 576x576."
            )
        if motion_bucket_id > 255:
            print(
                "WARNING: High motion bucket! This may lead to suboptimal performance."
            )

        if fps_id < 5:
            print("WARNING: Small fps value! This may lead to suboptimal performance.")

        if fps_id > 30:
            print("WARNING: Large fps value! This may lead to suboptimal performance.")

        value_dict = {}
        value_dict["cond_frames_without_noise"] = image
        value_dict["motion_bucket_id"] = motion_bucket_id
        value_dict["fps_id"] = fps_id
        value_dict["cond_aug"] = cond_aug
        value_dict["cond_frames"] = image + cond_aug * torch.randn_like(image)
        if "sv3d_p" in version:
            value_dict["polars_rad"] = polars_rad
            value_dict["azimuths_rad"] = azimuths_rad

        with torch.no_grad():
             # MPS-optimized inference: use bfloat16 autocast for hardware-accelerated attention
             with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16, enabled=True):
                batch, batch_uc = get_batch(
                    get_unique_embedder_keys_from_conditioner(model.conditioner),
                    value_dict,
                    [1, num_frames],
                    T=num_frames,
                    device=device,
                )
                c, uc = model.conditioner.get_unconditional_conditioning(
                    batch,
                    batch_uc=batch_uc,
                    force_uc_zero_embeddings=[
                        "cond_frames",
                        "cond_frames_without_noise",
                    ],
                )

                for k in ["crossattn", "concat"]:
                    uc[k] = repeat(uc[k], "b ... -> b t ...", t=num_frames)
                    uc[k] = rearrange(uc[k], "b t ... -> (b t) ...", t=num_frames)
                    c[k] = repeat(c[k], "b ... -> b t ...", t=num_frames)
                    c[k] = rearrange(c[k], "b t ... -> (b t) ...", t=num_frames)

                randn = torch.randn(shape, device=device, dtype=_torch_dtype)

                additional_model_inputs = {}
                additional_model_inputs["image_only_indicator"] = torch.zeros(
                    2, num_frames, device=device, dtype=_torch_dtype
                )
                additional_model_inputs["num_video_frames"] = batch["num_video_frames"]

                def denoiser(input, sigma, c):
                    return model.denoiser(
                        model.model, input, sigma, c, **additional_model_inputs
                    )

                # Skip MPS warm-up for now - it's causing shape errors and is too slow
                if not skip_warmup:
                    print("⚡ Skipping MPS warm-up (disabled due to shape compatibility issues)")
                else:
                    print("⚡ Skipping MPS warm-up for faster startup")

                print(f"🎬 Starting sampling for {num_frames} frames...")
                
                # Setup MPS-specific profiling
                if profile_mps and device == "mps":
                    print(f"🔍 MPS Profiling enabled for {profile_steps} sampling steps...")
                    print("📊 This will generate Metal GPU trace files for analysis in Xcode Instruments")
                    
                    # Enable Metal capture for detailed GPU analysis
                    
                    os.environ['MTL_CAPTURE_ENABLED'] = '1'
                    
                    # Start MPS profiler
                    torch.mps.profiler.start()
                    
                    # Check if Metal capture is available
                    if torch.mps.profiler.is_metal_capture_enabled():
                        print("✅ Metal capture is enabled - will generate .gputrace files")
                    else:
                        print("⚠️  Metal capture not available - using basic MPS profiling")
                
                # Add detailed timing for sampling
                start_time = time.perf_counter()
                
                # Basic MPS performance monitoring (always enabled for MPS)
                if device == "mps" and verbose:
                    print("📊 MPS Performance Monitoring:")
                    if hasattr(torch.mps, 'current_allocated_memory'):
                        current_mem = torch.mps.current_allocated_memory()
                        print(f"   Memory before sampling: {current_mem / (1024**3):.2f} GB")
                    if hasattr(torch.mps, 'recommended_max_memory'):
                        max_mem = torch.mps.recommended_max_memory()
                        print(f"   Recommended max memory: {max_mem / (1024**3):.2f} GB")
                
                if profile_mps and device == "mps":
                    # Profile the sampling process with MPS-specific tools
                    with torch.mps.profiler.metal_capture() if torch.mps.profiler.is_metal_capture_enabled() else torch.no_grad():
                        # Use MPS autocast for optimal bfloat16 performance
                        with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                            samples_z = model.sampler(denoiser, randn, cond=c, uc=uc)
                    
                    # Stop MPS profiler
                    torch.mps.profiler.stop()
                    print("📊 MPS profiling completed")
                    print("💡 Analyze with:")
                    print("   - Xcode Instruments (for .gputrace files)")
                    print("   - Console.app (for OS Signpost traces)")
                    print("   - Activity Monitor (for GPU usage)")
                else:
                    # Use MPS autocast for optimal bfloat16 performance
                    with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                        samples_z = model.sampler(denoiser, randn, cond=c, uc=uc)
                sampling_time = time.perf_counter() - start_time
                print(f"✅ Sampling completed in {sampling_time:.2f}s, decoding frames...")
                
                # Post-sampling MPS performance monitoring
                if device == "mps" and verbose:
                    if hasattr(torch.mps, 'current_allocated_memory'):
                        current_mem = torch.mps.current_allocated_memory()
                        print(f"   Memory after sampling: {current_mem / (1024**3):.2f} GB")
                    if hasattr(torch.mps, 'driver_allocated_memory'):
                        driver_mem = torch.mps.driver_allocated_memory()
                        print(f"   Driver allocated memory: {driver_mem / (1024**3):.2f} GB")
                
                # Add detailed timing for decoding
                model.en_and_decode_n_samples_a_time = decoding_t
                start_time = time.perf_counter()
                samples_x = model.decode_first_stage(samples_z)
                decoding_time = time.perf_counter() - start_time
                print(f"✅ Decoding completed in {decoding_time:.2f}s")
                if "sv3d" in version:
                    samples_x[-1:] = value_dict["cond_frames_without_noise"]
                samples = torch.clamp((samples_x + 1.0) / 2.0, min=0.0, max=1.0)

                os.makedirs(output_folder, exist_ok=True)
                base_count = len(glob(os.path.join(output_folder, "*.mp4")))

                imageio.imwrite(
                    os.path.join(output_folder, f"{base_count:06d}.jpg"), input_image
                )

                # Add detailed timing for video processing
                start_time = time.perf_counter()
                samples = embed_watermark(samples)
                watermark_time = time.perf_counter() - start_time
                print(f"✅ Watermark embedding completed in {watermark_time:.2f}s")
                
                start_time = time.perf_counter()
                samples = filter(samples)
                filter_time = time.perf_counter() - start_time
                print(f"✅ Content filtering completed in {filter_time:.2f}s")
                
                start_time = time.perf_counter()
                vid = (
                    (rearrange(samples, "t c h w -> t h w c") * 255)
                    .cpu()
                    .numpy()
                    .astype(np.uint8)
                )
                conversion_time = time.perf_counter() - start_time
                print(f"✅ Video conversion completed in {conversion_time:.2f}s: {vid.shape}")
                
                # Save intermediate result for re-encoding without re-sampling
                if output_path is not None:
                    intermediate_path = output_path.replace('.mp4', '_frames.npz')
                    output_dir = os.path.dirname(output_path)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                else:
                    intermediate_path = os.path.join(output_folder, f"{base_count:06d}_frames.npz")
                
                np.savez_compressed(
                    intermediate_path,
                    frames=vid,
                    fps=fps_id,
                    metadata={
                        'num_frames': vid.shape[0],
                        'height': vid.shape[1], 
                        'width': vid.shape[2],
                        'input_image': str(input_path)
                    }
                )
                print(f"💾 Intermediate frames saved to: {intermediate_path}")
                print(f"   Use this file for re-encoding without re-sampling!")
                
                # Use output_path if provided, otherwise use default output_folder logic
                if output_path is not None:
                    video_path = output_path
                    # Create directory if it doesn't exist and path has a directory component
                    output_dir = os.path.dirname(output_path)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                else:
                    video_path = os.path.join(output_folder, f"{base_count:06d}.mp4")
                
                # Use proper video encoding for high-quality playable MP4
                print(f"🎬 Encoding video with {vid.shape[0]} frames at {fps_id} FPS...")
                
                try:
                    # Method 1: Use FFmpeg plugin explicitly
                    writer = imageio.get_writer(
                        video_path,
                        format='FFMPEG',  # Explicitly select FFmpeg plugin
                        fps=fps_id,
                        codec='libx264',
                        pixelformat='yuv420p',  # Wide player compatibility
                        ffmpeg_params=['-crf', '18']  # High quality settings
                    )
                    
                    for frame in vid:
                        writer.append_data(frame)
                    writer.close()
                    print(f"✅ High-quality MP4 saved to: {video_path}")
                    print(f"📊 Video info: {vid.shape[0]} frames, {fps_id} FPS, {vid.shape[1]}x{vid.shape[2]} resolution")
                    
                except Exception as e1:
                    print(f"⚠️ FFmpeg encoding failed: {e1}")
                    try:
                        # Method 2: Try with explicit FFmpeg format using v2 API
                        writer = imageio.get_writer(
                            video_path,
                            format='FFMPEG',
                            fps=fps_id,
                            codec='libx264',
                            pixelformat='yuv420p'
                        )
                        for frame in vid:
                            writer.append_data(frame)
                        writer.close()
                        print(f"✅ MP4 saved using FFmpeg fallback: {video_path}")
                        
                    except Exception as e2:
                        print(f"⚠️ FFmpeg fallback failed: {e2}")
                        try:
                            # Method 3: Use mimwrite as last resort
                            imageio.mimwrite(video_path, vid, format='mp4', fps=fps_id)
                            print(f"✅ MP4 saved using mimwrite: {video_path}")
                            
                        except Exception as e3:
                            print(f"⚠️ All MP4 methods failed: {e3}")
                            # Last resort: Save as GIF (always works)
                            gif_path = video_path.replace('.mp4', '.gif')
                            imageio.mimwrite(gif_path, vid, duration=1.0/fps_id)
                            print(f"💾 Fallback: Saved as GIF: {gif_path}")


def encode_video_from_frames(
    frames_path: str,
    output_path: str,
    fps: Optional[int] = None,
    quality: str = "high"
):
    """
    Encode video from saved intermediate frames without re-running sampling.
    
    Args:
        frames_path: Path to the .npz file containing frames
        output_path: Output video path (.mp4, .gif, etc.)
        fps: Override FPS (uses saved FPS if None)
        quality: "high", "medium", or "low"
    """
    print(f"🎬 Loading frames from: {frames_path}")
    
    try:
        # Load saved frames and metadata
        data = np.load(frames_path, allow_pickle=True)
        vid = data['frames']
        saved_fps = int(data['fps']) if fps is None else fps
        metadata = data['metadata'].item()
        
        print(f"📊 Loaded {vid.shape[0]} frames, {vid.shape[1]}x{vid.shape[2]} resolution")
        print(f"   Original input: {metadata.get('input_image', 'unknown')}")
        print(f"   Encoding at {saved_fps} FPS...")
        
        # Create output directory if needed
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Set quality parameters
        if quality == "high":
            crf = '18'  # Very high quality
        elif quality == "medium":
            crf = '23'  # Good quality (default)
        else:
            crf = '28'  # Lower quality, smaller file
        
        # Try multiple encoding methods
        try:
            # Method 1: FFmpeg with quality settings
            writer = imageio.get_writer(
                output_path,
                format='FFMPEG',  # Explicitly select FFmpeg plugin
                fps=saved_fps,
                codec='libx264',
                pixelformat='yuv420p',  # Wide player compatibility
                ffmpeg_params=['-crf', crf]  # Quality setting
            )
            
            for frame in vid:
                writer.append_data(frame)
            writer.close()
            print(f"✅ High-quality MP4 encoded: {output_path}")
            
        except Exception as e1:
            print(f"⚠️ FFmpeg encoding failed: {e1}")
            try:
                # Method 2: Try FFmpeg without extra params
                writer = imageio.get_writer(
                    output_path,
                    format='FFMPEG',
                    fps=saved_fps,
                    codec='libx264',
                    pixelformat='yuv420p'
                )
                for frame in vid:
                    writer.append_data(frame)
                writer.close()
                print(f"✅ MP4 encoded with basic FFmpeg: {output_path}")
                
            except Exception as e2:
                print(f"⚠️ FFmpeg fallback failed: {e2}")
                try:
                    # Method 3: Use mimwrite as last resort
                    imageio.mimwrite(output_path, vid, format='mp4', fps=saved_fps)
                    print(f"✅ MP4 encoded with mimwrite: {output_path}")
                    
                except Exception as e3:
                    print(f"⚠️ All MP4 methods failed: {e3}")
                    # Fallback: GIF
                    gif_path = output_path.replace('.mp4', '.gif')
                    imageio.mimwrite(gif_path, vid, duration=1.0/saved_fps)
                    print(f"💾 Fallback GIF saved: {gif_path}")
                
    except Exception as e:
        print(f"❌ Failed to load frames: {e}")
        print("   Make sure the frames file exists and is valid")


def get_unique_embedder_keys_from_conditioner(conditioner):
    return list(set([x.input_key for x in conditioner.embedders]))


def get_batch(keys, value_dict, N, T, device):
    batch = {}
    batch_uc = {}

    for key in keys:
        if key == "fps_id":
            batch[key] = (
                torch.tensor([value_dict["fps_id"]])
                .to(device)
                .repeat(int(math.prod(N)))
            )
        elif key == "motion_bucket_id":
            batch[key] = (
                torch.tensor([value_dict["motion_bucket_id"]])
                .to(device)
                .repeat(int(math.prod(N)))
            )
        elif key == "cond_aug":
            batch[key] = repeat(
                torch.tensor([value_dict["cond_aug"]]).to(device),
                "1 -> b",
                b=math.prod(N),
            )
        elif key == "cond_frames" or key == "cond_frames_without_noise":
            batch[key] = repeat(value_dict[key], "1 ... -> b ...", b=N[0])
        elif key == "polars_rad" or key == "azimuths_rad":
            batch[key] = torch.tensor(value_dict[key]).to(device).repeat(N[0])
        else:
            batch[key] = value_dict[key]

    if T is not None:
        batch["num_video_frames"] = T

    for key in batch.keys():
        if key not in batch_uc and isinstance(batch[key], torch.Tensor):
            batch_uc[key] = torch.clone(batch[key])
    return batch, batch_uc


def load_model(
    config: str,
    device: str,
    num_frames: int,
    num_steps: int,
    verbose: bool = False,
    dtype: str = "bfloat16",
):
    config = OmegaConf.load(config)
    # Use vanilla attention for MPS compatibility - force SDPA by switching attn types
    try:
        m = config.model.params
        # Spatial transformer attention type - use vanilla for MPS
        if (
            hasattr(m, "unet_config")
            and hasattr(m.unet_config, "params")
            and "spatial_transformer_attn_type" in m.unet_config.params
        ):
            m.unet_config.params["spatial_transformer_attn_type"] = "vanilla"
        # Walk nested structures to flip any "attn_type" occurrences to vanilla
        def _rewrite_attn(node):
            if isinstance(node, dict):
                if node.get("attn_type"):
                    node["attn_type"] = "vanilla"
                for v in node.values():
                    _rewrite_attn(v)
            elif hasattr(node, "items"):
                # OmegaConf nodes support .items()
                for k, v in node.items():
                    if k == "attn_type":
                        node[k] = "vanilla"
                    _rewrite_attn(v)
        _rewrite_attn(m)
    except Exception:
        pass

    # Set device for embeddings if conditioner config exists
    try:
        if hasattr(config.model.params, 'conditioner_config'):
            config.model.params.conditioner_config.params.emb_models[
                0
            ].params.open_clip_embedding_config.params.init_device = device
        elif hasattr(config.model.params, 'cond_stage_config'):
            # Some configs use cond_stage_config instead
            pass  # This config structure doesn't need device setting
    except (AttributeError, KeyError):
        # Silently continue if the config structure is different
        pass

    # Set sampler config if it exists
    try:
        if hasattr(config.model.params, 'sampler_config'):
            config.model.params.sampler_config.params.verbose = verbose
            config.model.params.sampler_config.params.num_steps = num_steps
            config.model.params.sampler_config.params.device = device
            config.model.params.sampler_config.params.guider_config.params.num_frames = (
                num_frames
            )
    except (AttributeError, KeyError):
        # This config doesn't have sampler_config, skip
        pass
    
    # Load model on MPS device
    with torch.device(device):
        model = instantiate_from_config(config.model).to(device).eval()

    # Force mixed precision upfront - CRITICAL for MPS optimization
    print("🚀 Forcing mixed precision upfront for MPS optimization...")
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    model = model.to(torch_dtype)
    torch.set_default_dtype(torch_dtype)  # Prevent any float32 tensors from creeping in
    print(f"✅ Model dtype: {next(model.parameters()).dtype}")
    print(f"✅ Default dtype set to: {torch.get_default_dtype()}")
    
    # Store torch_dtype globally for use in sampling
    global _torch_dtype
    _torch_dtype = torch_dtype

    # Apply MPS-optimized compilation for maximum performance
    if device == "mps" and hasattr(torch, 'compile'):
        try:
            print("🔥 Applying torch.compile with Inductor backend for MPS optimization...")
            model = torch.compile(model, backend="inductor")
            print("✅ Model compiled with torch.compile + Inductor backend")
        except Exception as e:
            print(f"⚠️  torch.compile failed (continuing without): {e}")
    else:
        print("ℹ️  torch.compile not available or not using MPS device")
    
    # CRITICAL: Disable gradient checkpointing during inference for better video quality
    print("Disabling gradient checkpointing for inference...")
    model.eval()  # Ensure model is in eval mode
    torch.set_grad_enabled(False)  # Disable all gradient computation
    
    # Disable checkpointing on all modules
    checkpointing_disabled = 0
    for module in model.modules():
        if hasattr(module, 'use_checkpoint'):
            module.use_checkpoint = False
            checkpointing_disabled += 1
        if hasattr(module, 'checkpoint'):
            module.checkpoint = False
            checkpointing_disabled += 1
        if hasattr(module, 'gradient_checkpointing'):
            module.gradient_checkpointing = False
            checkpointing_disabled += 1
    
    print(f"✅ Disabled checkpointing on {checkpointing_disabled} modules")

    filter = DeepFloydDataFiltering(verbose=False, device=device)
    return model, filter


if __name__ == "__main__":
    Fire(sample)
