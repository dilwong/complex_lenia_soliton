# Complex Lenia dissipative soliton

This dataset is a minimal, standalone distribution of one numerically constructed
traveling dissipative soliton. It contains a plain NumPy array, the equation needed to
evolve it, a direct evolution video, and optional phase-response and collision
experiments. The data do not require the Complex Lenia engine `complex_lenia` that I
developed to find this solution.

The structure is a traveling circular blob surrounded by a (very faint and hard to see)
halo that moves with the blob.

## Files

| file | contents |
| --- | --- |
| `initial_condition.npy` | The complex profile $`\Phi(y,x)`$, shape $`256\times256`$, dtype `complex128` |
| `simulate.py` | Standalone NumPy RK4 simulator and optional video renderer |
| `evolution.mp4` | One-minute direct PDE evolution of that array |
| `phase_response_cascade.mp4` | The same initial array with a strong phase response term |
| `head_on_collision_phase.mp4` | Independent head-on collision test, with phase shown as hue |
| `scattering.png` | Fusion duration, deflection, and exit speed versus impact parameter |
| `README.md` | Equation, parameters, conventions, and minimal NumPy implementation |

SHA-256 checksums:

```text
df408129bdbc4762c5830b5554e5e8789073145a72feceba7b7cfcdf4309c8ee  initial_condition.npy
75517e53792014e05c7c657cf740e2cf12e22f3adceaf9a395c184b5d07c9dd9  simulate.py
7fe83d3f04f41091e7f09a00de23078286b11831c0ec02b522181140f775e69d  evolution.mp4
79cdb55d2567bf7cdff465208a546091e8d55589fe064182b776e9256f3cd8be  phase_response_cascade.mp4
e17340e2122b0cf7913c5d881f29da0952c6843c52e6c2bdd89131b4c6caeecb  head_on_collision_phase.mp4
1d1b895a4e3e3b2adf8ef84d599625711d75025a9ec53abe2d16f5cddcdae4aa  scattering.png
```

## PDE

The complex field $`\psi(x,y,t)`$ evolves on a periodic $`128\times128`$ square by

```math
\boxed{
\frac{\partial\psi}{\partial t}
=0.1i\nabla^2\psi
+\left[
0.1\exp\!\left(
-\frac{\left(K*|\psi|^2-0.15\right)^2}{2(0.04)^2}
\right)
-0.05
-0.005|\psi|^2
\right]\psi.
}
```

Equivalently, with $`\rho=|\psi|^2`$ and $`U=K*\rho`$,

```math
\partial_t\psi
=0.1i\nabla^2\psi
+\left[0.05G(U)-0.005\rho\right]\psi,
```

```math
G(U)=2\exp\!\left[-\frac{(U-0.15)^2}{2(0.04)^2}\right]-1.
```

The normalized radial kernel is sampled from

```math
\widetilde K(r)=
\begin{cases}
\displaystyle
\exp\!\left[-\frac12
\left(\frac{r/13-0.5}{0.15}\right)^2\right], & r\le13,\\[6pt]
0, & r>13,
\end{cases}
```

and normalized on the grid:

```math
K_{j\ell}=\frac{\widetilde K(r_{j\ell})}
{\sum_{m,n}\widetilde K(r_{mn})}.
```

The convolution is periodic.

Note that this is a generalization of Lenia (the cellular automaton / artificial life simulation)
to complex values, but it differs from conventional Lenia in two very important ways:
(1) it has a Schrödinger-like propagation term and
(2) it's multiplicative instead of additive (which made
dealing with floating-point numerical stability tricky...).

## Array and grid conventions

- `initial_condition.npy` stores only a standard NumPy array; no pickling is needed.
- Array indexing is `[y, x]`.
- The grid has $`N_x=N_y=256`$ and $`\Delta x=\Delta y=0.5`$.
- Grid point $`(j,\ell)`$ represents $`(y,x)=(0.5j,0.5\ell)`$.
- Both spatial directions are periodic with length 128.
- The physical mass is $`\Delta x^2\sum|\psi|^2`$.

For this array,

```text
physical mass       88.7025878968
maximum density      3.32472967017
```

Load it with:

```python
import numpy as np

psi = np.load("initial_condition.npy", allow_pickle=False)
assert psi.shape == (256, 256)
assert psi.dtype == np.complex128

rho = np.abs(psi) ** 2
mass = 0.5**2 * rho.sum()
print(mass)
```

## Minimal NumPy right-hand side

The following code reconstructs the spatial operator using only NumPy:

```python
import numpy as np

psi = np.load("initial_condition.npy", allow_pickle=False)

n = 256
dx = 0.5

# Periodic distances from the convolution origin at array index (0, 0).
indices = np.arange(n)
distance = np.minimum(indices, n - indices) * dx
yy, xx = np.meshgrid(distance, distance, indexing="ij")
radius = np.hypot(yy, xx)

kernel = np.zeros((n, n), dtype=float)
inside = radius <= 13.0
kernel[inside] = np.exp(
    -0.5 * ((radius[inside] / 13.0 - 0.5) / 0.15) ** 2
)
kernel /= kernel.sum()
kernel_hat = np.fft.fft2(kernel)

ky = 2 * np.pi * np.fft.fftfreq(n, d=dx)
kx = 2 * np.pi * np.fft.fftfreq(n, d=dx)
k_squared = ky[:, None] ** 2 + kx[None, :] ** 2

def rhs(field):
    density = np.abs(field) ** 2
    neighborhood = np.fft.ifft2(
        kernel_hat * np.fft.fft2(density)
    ).real
    growth = 2 * np.exp(
        -0.5 * ((neighborhood - 0.15) / 0.04) ** 2
    ) - 1
    laplacian = np.fft.ifft2(
        -k_squared * np.fft.fft2(field)
    )
    return 0.1j * laplacian + (0.05 * growth - 0.005 * density) * field
```

For example, one classical RK4 step is:

```python
def rk4_step(field, dt=0.05):
    k1 = rhs(field)
    k2 = rhs(field + 0.5 * dt * k1)
    k3 = rhs(field + 0.5 * dt * k2)
    k4 = rhs(field + dt * k3)
    return field + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

psi = rk4_step(psi)
```

No clipping, amplitude cap, real diffusion, de-aliasing, or external potential is
used.

The same initial condition also remains a traveling localized solution under a useful
**discrete version** of the dynamics. Here, “discrete” means that a finite-time update
map is treated as the model itself, rather than using RK4 to approximate the continuous
PDE. Define

```math
\Gamma(U,\rho)=0.05G(U)-0.005\rho,
```

and the two maps

```math
R_h[\psi]
=\exp\!\left[h\,\Gamma(K*|\psi|^2,|\psi|^2)\right]\psi,
```

```math
P_{\Delta t}[\psi]
=\mathcal F^{-1}\!\left[
e^{-0.1i|\mathbf k|^2\Delta t}\,\mathcal F[\psi]
\right].
```

One symmetric discrete update is

```math
\boxed{
\psi_{n+1}
=R_{\Delta t/2}\!\left[
P_{\Delta t}\!\left[R_{\Delta t/2}[\psi_n]\right]
\right].
}
```

The neighborhood and gain response are evaluated from the field entering each
$`R`$ step, so they are recomputed for the second half-step after propagation. This
composition has the PDE above as its $`\Delta t\to0`$ limit, but at finite
$`\Delta t`$ it is a distinct discrete dynamical system; $`\Delta t`$ is then a model
parameter, not an RK4 accuracy setting.

For this array, the symmetric map with $`\Delta t=0.2`$ was checked through
$`t=600`$. Relative to the PDE traveling-wave prediction, the final complex overlap
was $`0.999994`$, the density-profile error was $`0.267\%`$, and the physical mass
changed by $`0.127\%`$. Thus the structure works very well in the finite-step map too,
although these measurements do not prove that it is an exact relative orbit of that
map.

## Traveling-wave interpretation

The array is the $`t=0`$ profile in

```math
\psi(\mathbf x,t)
=e^{-i\omega t}\Phi(\mathbf x-\mathbf vt),
```

with

```math
\mathbf v=(0.4137178160,\ 0.0075060685),
\qquad
\omega=-0.4042949457.
```

It numerically satisfies

```math
0.1i\nabla^2\Phi
+\left[0.05G(K*|\Phi|^2)-0.005|\Phi|^2\right]\Phi
+v_x\partial_x\Phi+v_y\partial_y\Phi+i\omega\Phi=0
```

with normalized residual

```math
\frac{\left\|
0.1i\nabla^2\Phi
+[0.05G(K*|\Phi|^2)-0.005|\Phi|^2]\Phi
+\mathbf v\cdot\nabla\Phi+i\omega\Phi
\right\|_2}{\|\Phi\|_2}
=6.75\times10^{-8}.
```

This is a high-accuracy numerical dissipative soliton, not a known closed-form function
or an analytical existence proof.

## Optional phase response term

The base solitary wave has no explicit phase-response term: $`\Omega=0`$. A useful
extension is

```math
\partial_t\psi
=0.1i\nabla^2\psi
+\left[0.05G(U)-0.005\rho\right]\psi
-i\Omega(U,\rho)\psi,
```

with

```math
\boxed{
\Omega(U,\rho)=-\chi G(U)+g\rho.
}
```

The neighborhood field controls local phase rotation, while local density supplies an
additional nonlinear phase shift. I sometimes call this term `conservative_flow`
because, if the real gain-loss term $`[0.05G(U)-0.005\rho]\psi`$ were removed,
the remaining dispersive and phase-response dynamics

```math
\partial_t\psi=0.1i\nabla^2\psi-i\Omega(U,\rho)\psi
```

would obey the source-free continuity equation

```math
\partial_t\rho+\nabla\cdot\mathbf j=0,
\qquad
\mathbf j=0.2\,\operatorname{Im}(\psi^*\nabla\psi).
```

Thus, the phase response changes phase and redirects density current without directly
creating or destroying density. The name does not mean the complete PDE with the
gain-loss term is conservative, so this document simply calls it the **phase response
term**.

Writing $`\psi=\sqrt\rho e^{i\theta}`$ gives $`\mathbf j=0.2\rho\nabla\theta`$.
Therefore, $`\Omega`$ changes phase gradients and density transport even though it does not
appear directly in the density source term. The altered density then feeds back through
$`U=K*\rho`$ and the gain-loss response.
Consequently, tuning $`\chi`$ and $`g`$ can change the qualitative behavior rather
than merely recolor the phase.

Starting from the exact same `initial_condition.npy`, the observed regimes were:

| $`\chi`$ | $`g`$ | observed behavior |
| ---: | ---: | --- |
| 0 | 0 | rigid traveling dissipative solitary wave |
| 0.05 | 0.02 | localized core with a breathing halo; bounded through at least $`t=5000`$ |
| 0.10 | 0.04 | growing halo, outward shell, azimuthal breakup, and packet-nucleation cascade |

The strong demonstration uses

```math
\Omega(U,\rho)=-0.10G(U)+0.04\rho,
```

so its full PDE is

```math
\boxed{
\partial_t\psi
=0.1i\nabla^2\psi
+\left[0.05G(K*|\psi|^2)-0.005|\psi|^2\right]\psi
-i\left[-0.10G(K*|\psi|^2)+0.04|\psi|^2\right]\psi.
}
```

## Collision experiments

The collision experiment starts with two independent copies of
`initial_condition.npy`. One copy is reflected by $`x\mapsto-x`$, which reverses its
horizontal velocity because the PDE is reflection symmetric. The two profiles are
centered 64 physical units apart and added in phase:

```math
\psi(x,y,0)
=\Phi(x+32,y)+\Phi(-x+32,y),
```

where translations and coordinates are understood periodically. Their measured
initial normalized cross-overlap is $`3.3\times10^{-10}`$, so they begin as genuinely
separate packets. The combined field is then evolved with the same PDE and classical
RK4 parameters as the direct evolution: $`dt=0.05`$, with no clipping or other
stabilization.

Near impact, the two density peaks merge into a strongly distorted high-density state.
They subsequently separate and recover as two localized traveling packets. Because the
domain is periodic, the video contains approximately four head-on encounters by
$`t=600`$, and the packets re-emerge after every one.

The scattering is not elastic. After the fourth encounter, each outgoing packet has a
subpixel-aligned complex overlap of about $`0.942`$ with its corresponding original
profile inside a localized measurement window, its density-profile error there is about
$`24\%`$, and the total mass of the pair is about $`8\%`$ above its initial value. The
experiment therefore supports the stronger
description **collision-surviving dissipative solitary waves**, but not exact elastic
solitons of an integrable system. A symmetric head-on collision alone also cannot tell
whether individually labeled packets transmit or reflect, because those alternatives
produce the same unlabeled final configuration.

Repeating the collision at a range of **impact parameters** $`b`$ - the perpendicular
distance between the two incoming trajectories, in the same physical units as the domain -
resolves the labeling ambiguity and reveals the interaction's structure. For scale, the
density profile has a full width at half maximum of about $`5.0`$, a width at ten percent of
peak of $`8.5`$, and a mass-weighted RMS radius of $`3.81`$, while the kernel reaches out to
$`r=13`$. Across every impact parameter tested, from exactly head-on out to $`b=32`$, **two
packets always re-emerge** - no annihilation, no permanent bound state, no collapse.

The deflection of the outgoing packets passes smoothly through zero near $`b\approx4.85`$.
At smaller impact parameters the packets are pulled across the collision axis and their
tracks cross; at larger ones they are pushed apart and their tracks diverge. The interaction
is therefore **effectively attractive at small impact parameters and repulsive at large
impact parameters**. The collision deflects the packets at most five degrees on each side
of the crossing: $`-4.9`$ degrees near $`b=3`$ to $`4`$, and $`+5.1`$ degrees at $`b=7`$.
Past $`b\approx13`$, the deflection drops to below a degree. That the interaction reaches
as far as it does is a consequence of the nonlocal kernel of radius $`13`$, which couples
the packets well past the point where their visible cores stop overlapping.

When $`b\ge8`$, the packets never form a single connected component and are distinguishable.
The solitons do not reflect each other but are transmitted. For $`b<8`$, we observe a genuine
fused phase - a single connected lump at nearly twice the single-packet peak density lasting
up to 13 time units - during which the two constituents are not separately identifiable at all.

![Impact-parameter scattering results](scattering.png)

The plot summarizes the measured fusion duration, outgoing deflection, and exit speed.
The pale points in the first two panels use sub-grid spectral placement to resolve the
transition region more finely than integer-grid placement permits.

## Noise perturbation test

The collision experiments probe the packet with another copy of itself. A complementary
test probes it with unstructured noise. Additive complex Gaussian noise is applied across
the whole domain at amplitude $`\varepsilon\max|\Phi|`$ and the perturbed field is evolved
to $`t=300`$.

Up to $`\varepsilon=0.1`$ the packet absorbs the perturbation without lasting damage: the
mass returns to within a relative difference of $`7\times10^{-4}`$, about $`0.07\%`$, of
its original value, and the peak density returns to $`3.32`$. Over these tests the packet
behaves as an attractor rather than a knife-edge state - the property that makes it
observable in practice and not merely a solution on paper - though finite-time evolution of
finite perturbations is empirical evidence for that, not a proof.

At $`\varepsilon=0.3`$ the outcome changes, but the field does not blow up: it remains
finite and instead nucleates a domain-wide population of new structures. This is a property
of the medium rather than of the packet. A noise-only control with no packet present
nucleates just as readily from the same seed, while $`\varepsilon=0.1`$ noise alone decays
to zero.

## Videos

`evolution.mp4` is a direct numerical evolution from `initial_condition.npy` using
RK4 with $`dt=0.05`$:

```text
resolution          256 x 256
video duration      60 seconds
frame rate          30 fps
frame count         1800
PDE steps/frame     10
simulated interval  t = 0 through 899.5
```

The interval corresponds to approximately three circuits of the periodic domain. The
object should translate and undergo uniform global phase rotation while retaining its
comoving shape.

`phase_response_cascade.mp4` starts from the same
`initial_condition.npy`, but adds the strong phase response

```math
\Omega(U,\rho)=-0.10G(U)+0.04\rho.
```

The original localized packet develops a bright circular halo. The shell expands,
becomes unstable around its circumference, and nucleates many localized daughter
packets until the periodic domain contains a large population. The daughters visually
resemble the parent, but their equality to the parent traveling-wave profile has not
been measured; “replication cascade” describes the observed morphology rather than
claiming exact self-reproduction.

```text
resolution          256 x 256
video duration      60 seconds
frame rate          30 fps
frame count         1800
PDE steps/frame     10
simulated interval  t = 0 through 899.5
```

`head_on_collision_phase.mp4` shows the independent collision test described above.
Hue represents the complex phase $`\arg\psi`$, while frame-normalized brightness
represents density $`|\psi|^2`$.

```text
resolution          256 x 256
video duration      20.03 seconds
frame rate          30 fps
frame count         601
PDE steps/frame     20
simulated interval  t = 0 through 600
```

## Running the standalone simulation

The standalone `simulate.py` implements the NumPy right-hand side and RK4 calculation
above. The PDE evolution needs only NumPy:

```bash
python simulate.py --time 100 --final reproduced_final.npy
```

To reproduce the full direct-evolution video, install the optional video dependencies
with `pip install imageio imageio-ffmpeg`, then run:

```bash
python simulate.py --time 899.5 --video reproduced_evolution.mp4
```

The phase-response cascade uses the same initial condition and adds the documented
$`\chi=0.10`$ and $`g=0.04`$ response:

```bash
python simulate.py --time 899.5 --chi 0.10 --g 0.04 \
  --video reproduced_phase_response.mp4
```

Phase is shown as hue in the default `composite` view. To make the faint halo easier to
see, apply a nonlinear brightness scale without changing the simulated field:

```bash
python simulate.py --time 899.5 --brightness-gamma 0.35 \
  --video halo_enhanced.mp4
```

Use `--view density` for a grayscale density video. Run `python simulate.py --help` for
all output and rendering options.
