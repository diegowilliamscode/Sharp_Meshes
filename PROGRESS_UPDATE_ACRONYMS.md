# Sharp Meshes — acronym cheat sheet

Slide numbers follow Sharp Meshes – Progress Update-3.pdf. Page numbers count from the title slide. Use the short explanation after each name if someone asks what it does.

## Pages 1–2 · Objective and scores

- **ECE** — Electrical and Computer Engineering, the course prefix.
- **3D / 2D** — Three-dimensional / two-dimensional. The phone records 2D images of a 3D scene.
- **SNR** — Signal-to-noise ratio. Higher means the underlying signal stands out more clearly above noise. **dB** means decibels, the logarithmic unit used here.
- **CAD** — Computer-aided design. The digital model of a printed object gives you known geometry to compare with the scan.
- **ArUco** — Augmented Reality, University of Córdoba. Say “the printed square markers.” Their known 42 mm width sets the reconstruction’s physical scale. [ArUco library](https://github.com/paroj/aruco)
- **SfM** — Structure from motion. Match points across overlapping photos to estimate camera poses and a sparse set of 3D points. A pose is the camera’s position and orientation.
- **PSNR** — Peak signal-to-noise ratio. Measures pixel error against a reference image on a decibel scale. Higher is better.
- **SSIM** — Structural similarity index. Compares local brightness, contrast, and structure with a reference image. Higher is better.
- **LPIPS** — Learned Perceptual Image Patch Similarity. Compares image patches using neural-network features. The reported value is a distance, so lower means more similar. [Authors’ implementation](https://github.com/richzhang/PerceptualSimilarity)
- **GT / pseudo-GT** — Ground truth / pseudo-ground truth. A measured reference is ground truth. A render from a clean reconstruction is a proxy reference in this project.
- **SIDD** — Smartphone Image Denoising Dataset. Real smartphone noise examples used to train or evaluate denoisers.
- **F-score at 2 or 5 mm** — Combines precision and recall at a distance tolerance. Do the reconstructed points lie close to the reference, and how much of the reference did they recover? Higher is better.
- **Dex3-1** — The Unitree robotic hand model named in the planned simulated grasp test.
- **GoPro** — On these pages, the name of the paired blurred/sharp image benchmark.

## Pages 3–4 · Blur and noise

- **A1 / A2** — The deck’s labels for the two artifacts. A1 is motion blur. A2 is low-light noise.
- **PSF** — Point spread function. The streak a single point makes in an image. Its shape supplies the blur kernel.
- **RL-TV** — Richardson–Lucy deconvolution with total variation regularization. Richardson–Lucy uses the estimated kernel to undo blur. Total variation helps control noise amplification while preserving edges.
- **NAFNet** — Nonlinear Activation Free Network. An image-restoration network. The suffix on each checkpoint tells you what data it was trained on. [NAFNet paper](https://arxiv.org/abs/2204.04676)
- **3DGS / 2DGS** — 3D Gaussian splatting / 2D Gaussian splatting. The first fits 3D ellipsoids, the second fits oriented disk-like elements in 3D space. Both can render new views. The talk evaluates surfaces recovered from them.
- **ISO** — The camera’s standardized exposure sensitivity setting. Here it tracks how strongly the camera amplifies the recorded signal. The name comes from the International Organization for Standardization.
- **GAT** — Generalized Anscombe transform. Makes noise variance more nearly constant across brightness levels so a denoiser can handle it more consistently.
- **BM3D** — Block-matching and 3D filtering. Finds similar image patches, stacks them into groups, and filters each group. Here “3D” refers to a stack of patches inside the denoiser.
- **NAFNet-SIDD** — The NAFNet checkpoint trained for denoising on the Smartphone Image Denoising Dataset.

## Pages 5–6 · Pipeline and datasets

- **COLMAP** — The reconstruction software used for the pose step. Say “COLMAP matches features and estimates where the camera was for each frame.”
- **MVS / OpenMVS** — Multi-view stereo / the open-source software implementing it here. Once camera poses are known, corresponding image details seen from different angles supply depth estimates for a dense surface.
- **TSDF** — Truncated signed distance function. A volume stores estimated distances to a surface over a limited range. The zero-distance boundary gives the mesh surface.
- **YCB** — Yale–CMU–Berkeley Object and Model Set. A collection of household objects with reference models. CMU is Carnegie Mellon University. [YCB benchmark](https://www.ycbbenchmarks.com/)
- **ScanNet++** — The indoor-scene dataset on page 6 pairing phone imagery with laser-scan geometry.
- **Gyro** — Gyroscope. Measures the phone’s angular velocity. At 100 Hz it takes about 100 readings per second.

## Pages 7–14 · Results and next steps

- **REDS / NAFNet-REDS** — REalistic and Dynamic Scenes / the NAFNet deblurring checkpoint trained on that dataset. This is the checkpoint used for the laptop result on page 7. [REDS dataset](https://seungjunnah.github.io/Datasets/reds.html)
- **RMS** — Root mean square. Square the errors, average them, then take the square root. Board RMS measures departures from a plane in millimeters. Larger deviations count more heavily, and lower is better.
- **Reproj. / pts / ref.** — Reprojection error / points / reference. Reprojection error measures the distance in pixels between an observed feature and where its reconstructed 3D point projects back into the image.
- **CPU / M1 / T4** — Central processing unit / Apple M1 chip / NVIDIA T4 graphics processing unit (GPU). On page 9, OpenMVS ran on the M1 CPU and 2DGS ran on a Colab T4.
- **BAD-Gaussians** — Bundle Adjusted Deblur Gaussian Splatting. A planned comparison that models camera motion during exposure while learning the scene and refining poses. [BAD-Gaussians paper](https://arxiv.org/abs/2403.11831)

Slides 9–10 compare reconstruction methods on the laptop. Slides 11–12 show OpenMVS meshes across exposures for the can and box. Slide 13 compares the three methods on both objects.

## Units and symbols on the slides

- **T, s, ms** — Exposure time, seconds, milliseconds. A 5 ms exposure leaves the shutter open for 0.005 seconds.
- **Hz, rad/s** — Hertz (samples per second here), radians per second (camera rotation speed).
- **px, mm, Ø, ≤** — Pixels, millimeters, diameter, less than or equal to. “Board ≤ 2 mm” is the percentage of evaluated board samples within two millimeters of the reference plane.
- **Page 3 blur equation** — x is the sharp image, k the blur kernel, ⊛ convolution, n the noise, and y the observed image. λ controls the regularization strength.
- **Page 4 noise equation** — The Poisson term P models photon-counting noise, and the Gaussian term N models read noise. α is the gain parameter and σ² is the read-noise variance.
