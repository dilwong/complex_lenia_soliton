#!/usr/bin/env python3
"""Evolve the Complex Lenia dissipative soliton from initial_condition.npy.

The simulation itself requires only NumPy. Video export additionally requires
imageio with its FFmpeg backend (``pip install imageio imageio-ffmpeg``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


N = 256
DX = 0.5
KERNEL_RADIUS = 13.0
KERNEL_MU = 0.5
KERNEL_SIGMA = 0.15
GROWTH_MU = 0.15
GROWTH_SIGMA = 0.04
DISPERSION = 0.1
GAIN = 0.05
SATURATION = 0.005


def spatial_operators() -> tuple[np.ndarray, np.ndarray]:
    """Return the Fourier-space convolution kernel and squared wave number."""
    indices = np.arange(N)
    distance = np.minimum(indices, N - indices) * DX
    yy, xx = np.meshgrid(distance, distance, indexing="ij")
    radius = np.hypot(yy, xx)

    kernel = np.zeros((N, N), dtype=float)
    inside = radius <= KERNEL_RADIUS
    kernel[inside] = np.exp(
        -0.5
        * ((radius[inside] / KERNEL_RADIUS - KERNEL_MU) / KERNEL_SIGMA) ** 2
    )
    kernel /= kernel.sum()

    ky = 2.0 * np.pi * np.fft.fftfreq(N, d=DX)
    kx = 2.0 * np.pi * np.fft.fftfreq(N, d=DX)
    k_squared = ky[:, None] ** 2 + kx[None, :] ** 2
    return np.fft.fft2(kernel), k_squared


def make_rhs(kernel_hat: np.ndarray, k_squared: np.ndarray, chi: float, g: float):
    """Construct the documented PDE right-hand side."""

    def rhs(field: np.ndarray) -> np.ndarray:
        density = np.abs(field) ** 2
        neighborhood = np.fft.ifft2(
            kernel_hat * np.fft.fft2(density)
        ).real
        growth = 2.0 * np.exp(
            -0.5 * ((neighborhood - GROWTH_MU) / GROWTH_SIGMA) ** 2
        ) - 1.0
        laplacian = np.fft.ifft2(-k_squared * np.fft.fft2(field))
        phase_response = -chi * growth + g * density
        return (
            1j * DISPERSION * laplacian
            + (GAIN * growth - SATURATION * density) * field
            - 1j * phase_response * field
        )

    return rhs


def rk4_step(field: np.ndarray, dt: float, rhs) -> np.ndarray:
    """Advance one classical fourth-order Runge--Kutta step."""
    k1 = rhs(field)
    k2 = rhs(field + 0.5 * dt * k1)
    k3 = rhs(field + 0.5 * dt * k2)
    k4 = rhs(field + dt * k3)
    return field + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Convert equally shaped HSV arrays to an 8-bit RGB image."""
    h6 = np.mod(hue, 1.0) * 6.0
    rgb = np.empty(hue.shape + (3,), dtype=np.uint8)
    for channel, offset in enumerate((5.0, 3.0, 1.0)):
        k = np.mod(offset + h6, 6.0)
        ramp = np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)
        rgb[..., channel] = (
            np.clip(value - value * saturation * ramp, 0.0, 1.0) * 255.0
        ).astype(np.uint8)
    return rgb


def render(field: np.ndarray, view: str, gamma: float) -> np.ndarray:
    """Render density, or phase as hue and density as brightness."""
    density = np.abs(field) ** 2
    peak = float(density.max())
    value = np.zeros_like(density) if peak == 0.0 else (density / peak) ** gamma
    if view == "density":
        gray = (255.0 * value).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)

    threshold = 1e-4
    hue = (np.angle(field) + np.pi) / (2.0 * np.pi)
    saturation = np.where(density >= threshold, 1.0, 0.0)
    return hsv_to_rgb(hue, saturation, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initial",
        type=Path,
        default=Path(__file__).with_name("initial_condition.npy"),
        help="complex NumPy initial condition (default: beside this script)",
    )
    parser.add_argument("--time", type=float, default=100.0, help="simulated end time")
    parser.add_argument("--dt", type=float, default=0.05, help="RK4 timestep")
    parser.add_argument("--chi", type=float, default=0.0, help="phase-response chi")
    parser.add_argument("--g", type=float, default=0.0, help="phase-response g")
    parser.add_argument("--video", type=Path, help="optional MP4 output path")
    parser.add_argument("--fps", type=int, default=30, help="video frame rate")
    parser.add_argument(
        "--steps-per-frame", type=int, default=10, help="PDE steps between video frames"
    )
    parser.add_argument(
        "--view", choices=("composite", "density"), default="composite"
    )
    parser.add_argument(
        "--brightness-gamma",
        type=float,
        default=1.0,
        help="brightness exponent; values below 1 reveal faint halos",
    )
    parser.add_argument("--final", type=Path, help="optional final .npy output path")
    parser.add_argument(
        "--progress-every", type=int, default=1000, help="print every this many steps"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.time < 0.0 or args.dt <= 0.0:
        raise SystemExit("--time must be nonnegative and --dt must be positive")
    if args.steps_per_frame < 1 or args.fps < 1 or args.brightness_gamma <= 0.0:
        raise SystemExit("frame settings and --brightness-gamma must be positive")

    field = np.load(args.initial, allow_pickle=False)
    if field.shape != (N, N) or not np.iscomplexobj(field):
        raise SystemExit(f"expected a complex {(N, N)} array, got {field.shape} {field.dtype}")
    field = np.asarray(field, dtype=np.complex128)

    steps_float = args.time / args.dt
    steps = int(round(steps_float))
    if not np.isclose(steps * args.dt, args.time, rtol=0.0, atol=1e-12):
        raise SystemExit("--time must be an integer multiple of --dt")

    kernel_hat, k_squared = spatial_operators()
    rhs = make_rhs(kernel_hat, k_squared, args.chi, args.g)

    writer = None
    if args.video is not None:
        try:
            import imageio.v2 as imageio
        except ImportError as error:
            raise SystemExit(
                "video export requires: pip install imageio imageio-ffmpeg"
            ) from error
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(args.video),
            fps=args.fps,
            codec="libx264",
            format="FFMPEG",
            macro_block_size=None,
        )
        writer.append_data(render(field, args.view, args.brightness_gamma))

    try:
        for step in range(1, steps + 1):
            field = rk4_step(field, args.dt, rhs)
            if not np.isfinite(field).all():
                raise RuntimeError(f"non-finite field at step {step}")
            if writer is not None and (
                step % args.steps_per_frame == 0 or step == steps
            ):
                writer.append_data(render(field, args.view, args.brightness_gamma))
            if args.progress_every and (
                step % args.progress_every == 0 or step == steps
            ):
                density = np.abs(field) ** 2
                mass = DX**2 * density.sum()
                print(
                    f"step={step:6d} t={step * args.dt:9.3f} "
                    f"mass={mass:14.9f} max_density={density.max():12.8f}",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.close()

    if args.final is not None:
        args.final.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.final, field, allow_pickle=False)


if __name__ == "__main__":
    main()
