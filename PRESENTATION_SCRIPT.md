# Sharp Meshes — Progress Update Script (~8 min)

Follows the slide order in `Sharp Meshes – Revised Progress Update.pptx`. Times match your speaker notes and add up to 8:00. Speaking pace is about 140 words per minute. **Bold** marks words to stress. Slides 9–12 are backup, for Q&A only.

---

## Slide 1 — Title (0:30)

> Hi, I'm Diego. My project is **Sharp Meshes from Shaky Cameras**.
>
> These are five pictures of the same soup can: one bright reference and four dim captures. All of them came from an iPhone held in my hand. If a robot built a 3D model from these images and then tried to grab the can, where would its fingers actually land? That's the question behind this project.

## Slide 2 — Objective / Problem statement (0:55)

> Phone captures run into two problems. If you move the camera, you get **motion blur**. In dim light you either keep the shutter open longer, which adds more blur, or you raise the ISO, which adds **noise**. Both damage the 3D reconstruction.
>
> So I'm asking two questions. **First: does restoring the images, by deblurring or denoising them, actually improve the shape of the reconstructed object?** **Second: if the camera moves at a fixed speed, which exposure gives the smallest surface error?**
>
> Why care about millimeters? A robot hand closes on the reconstructed surface, and an error of a few millimeters can move its contact points.
>
> I measure at four levels. Mesh error comes first: Chamfer distance, F-score at 2 and 5 mm, normal consistency, and floater area. Then pose quality, image quality, and, as a stretch goal, simulated grasping. The key design choice is that every result is **paired**. I reconstruct the original frames and the restored frames from the same recording, then subtract the errors. A positive difference means restoration made the mesh **worse**.
>
> For the pilot, my metric is **board RMS**: the root-mean-square distance from the reconstructed calibration board to its true plane.

## Slide 3 — Laptop pilot: deblurring raised error (1:20)

> Here is the first paired result, and it **wasn't** what I expected.
>
> I recorded a shaky pass over a laptop at a 5 ms shutter and ran the frames through NAFNet, a pretrained deblurring network. You can see the printed label gets visibly sharper. Then I meshed both versions with OpenMVS.
>
> The original frames gave **0.77 mm** board RMS. The deblurred frames gave **1.02 mm** with the camera poses held fixed, and 0.97 mm when the poses were re-estimated. In both cases, restoration **increased** the error, by 0.25 and 0.20 mm.
>
> The fixed-pose run is the cleanest test. The same 63 frames registered in every run, and the camera geometry is identical, so the only thing that changed was the pixels.
>
> One caveat: I reran the original and got 0.70 mm, so the run-to-run noise is about 0.07 mm. The effect is bigger than that, but it comes from a single capture, so I need independent captures before calling it real.
>
> *(If asked: I used the REDS checkpoint because the GoPro checkpoint diverged on dark image tiles.)*

## Slide 4 — Capture and restoration (0:55)

> Why do exposure and restoration interact? **Shutter time sets both blur and noise.** In dim light I sweep the shutter from 5 to 25 ms. Longer exposures collect more light, but at the same camera speed they smear each edge across more pixels.
>
> To make passes comparable, I use the gyroscope to match camera speed, and I log the actual shutter, ISO, and brightness for every pass.
>
> For each degradation I compare a **classical** method with a **learned** one. For blur: gyro-guided Richardson–Lucy versus NAFNet-REDS. For noise: calibrated GAT plus BM3D versus NAFNet-SIDD. Both learned models share the same architecture, which keeps that comparison controlled.
>
> To be clear about status: only the NAFNet-REDS deblur on the laptop is done as a full paired experiment. The others are planned next.

## Slide 5 — Datasets (0:50)

> For data, I use public benchmarks for references. GoPro and SIDD provide image ground truth for deblurring and denoising. YCB and ScanNet++ provide geometry ground truth.
>
> My own captures use an iPhone 17 Pro Max with gyro logging and a printed ArUco board for metric scale. So far I have three pilot subjects:
> - the **laptop** shake test, fully processed. The gyro trace had no gaps and all 630 frames matched their camera metadata.
> - a **soup can** with a bright reference and four dim passes, meshed and scored.
> - a **pasta box** with dim passes. Both bright box passes came out blurred, so it has no sharp reference yet.
>
> By December 5 the goal is 10 objects, four of them CAD prints, plus 5 scenes, at about 8,000 frames total.

## Slide 6 — Soup can exposure sweep (1:20)

> This is the exposure sweep on the can using **original, unrestored** frames.
>
> The bright 5 ms reference is best on every measure: 143 3D points per frame and 0.87 mm board RMS. The marker measures 42.11 mm against a true 42.
>
> In the dim passes, 5 ms is noise-limited. Points per frame drop to 41 and board error rises to 1.51 mm. Going to 8.3 and 16.7 ms helps: points go up and error drops to about 1.3 mm. At 25 ms things break. Blur creates stray surfaces, board RMS jumps to **6.33 mm**, and only **60%** of the board could be scored.
>
> So there's a hint of a sweet spot in the middle. But I want to be careful. Auto-exposure and autofocus were on, the two shortest passes hit the ISO ceiling, and each setting is a single handheld pass. This describes exposure conditions only. It says nothing yet about whether denoising helps. Ranking the shutter settings needs repeated captures.

## Slide 7 — Object pilot: box dimensions (1:00)

> Does the pipeline produce real metric geometry? I measured the pasta box at 38 by 93 by 188 mm. OpenMVS recovered **39.6 by 93.8 by 187.9**. The largest difference is 1.6 mm, and the cardboard itself varies by about a millimeter depending on where you measure.
>
> This, plus its lowest board error on the laptop, is why I chose **OpenMVS as the primary backend** for the restoration comparison. The Gaussian-splatting backends are smoother or faster to view, but less accurate here. I can show that in backup.
>
> The can still needs a caliper reference.

## Slide 8 — Held-out experiment, target Dec 5 (1:10)

> Here's the plan for the final result. The key question: **does restoration preserve a measured feature, like a hole or a rim?**
>
> - **Nov 20–22:** capture a textured CAD print with a hole or rim, record a sharp reference, and record dark and flat frames for noise calibration.
> - **Nov 23–24:** on the dim can pass, compare original, GAT+BM3D, and NAFNet-SIDD, and test gyro deblurring on a blur pass.
> - **Nov 25–29:** repeat the shutter sweep on held-out captures with focus and lighting locked and gyro speeds matched.
> - **Nov 30–Dec 5:** score feature size, CAD F-score at 2 mm, and coverage, first with fixed poses and then with re-estimated poses.
>
> I'll pick the restoration settings on development captures and **freeze them** before scoring the held-out passes, so I'm not tuning on the test set. The final figure will be paired surface error versus shutter time, with coverage at each setting. Thank you, and I'm happy to take questions.

---

## Acronyms and terms

| Term | Stands for / meaning |
|---|---|
| **SfM** | Structure from Motion: estimates camera poses and sparse 3D points from overlapping images |
| **COLMAP** | Standard open-source SfM / multi-view stereo software (a name, not an acronym) |
| **MVS / OpenMVS** | Multi-View Stereo: dense surface reconstruction once poses are known. OpenMVS is the open-source library |
| **2DGS / 3DGS** | 2D / 3D Gaussian Splatting: scenes represented as many small Gaussian blobs (2D = flat disks, 3D = ellipsoids), optimized to re-render the photos |
| **TSDF** | Truncated Signed Distance Function: fuses depth maps into a volume and extracts a mesh (how splats become meshes) |
| **ArUco** | Augmented Reality, University of Córdoba: printed square fiducial markers (42 mm here) that fix metric scale |
| **RMS** | Root Mean Square: the error measure for board distance |
| **CAD** | Computer-Aided Design: ground-truth model for 3D-printed objects |
| **Chamfer distance** | Average nearest-point distance between two surfaces, in both directions |
| **F-score @ 2/5 mm** | Harmonic mean of precision (reconstruction is near truth) and recall (truth is covered), within a 2 or 5 mm threshold |
| **Normal consistency** | How well surface orientations agree with ground truth |
| **Floaters** | Stray, disconnected surfaces floating in space (typical of splatting with noisy views) |
| **Reprojection error (px)** | Pixel distance between a detected feature and where its 3D point projects back into the image |
| **PSNR** | Peak Signal-to-Noise Ratio (pixel fidelity, dB) |
| **SSIM** | Structural Similarity Index Measure |
| **LPIPS** | Learned Perceptual Image Patch Similarity (deep-feature perceptual distance) |
| **SNR** | Signal-to-Noise Ratio. For photon noise, SNR ∝ √T (exposure time) |
| **ISO** | Sensor gain setting (named after the International Organization for Standardization). Higher ISO = brighter but noisier |
| **RL-TV** | Richardson–Lucy deconvolution with Total Variation regularization. "Gyro-guided" = blur kernel computed from gyroscope rotation |
| **NAFNet** | Nonlinear Activation Free Network: an efficient image-restoration CNN |
| **REDS** | REalistic and Dynamic Scenes: video deblurring dataset (NAFNet-REDS checkpoint) |
| **GoPro dataset** | 3,214 blurred/sharp image pairs, standard deblurring benchmark |
| **SIDD** | Smartphone Image Denoising Dataset (real phone noise) |
| **GAT** | Generalized Anscombe Transform: turns Poisson–Gaussian noise into roughly constant-variance Gaussian noise so a Gaussian denoiser works |
| **BM3D** | Block-Matching and 3D filtering: classical state-of-the-art denoiser |
| **BayesShrink** | Classical wavelet-thresholding denoiser (baseline) |
| **Poisson–Gaussian** | Noise model var = α·I + σ²: signal-dependent shot noise plus constant read noise |
| **YCB** | Yale-CMU-Berkeley object set (scanned meshes of everyday objects) |
| **ScanNet++** | Indoor scenes with iPhone video plus laser-scan ground truth |
| **Dex3-1** | Unitree's three-fingered dexterous robot hand (simulated grasp stretch goal) |
| **H.264** | Video compression codec the iPhone uses. It alters noise statistics |
| **T4 / M1 / Nautilus** | Colab's NVIDIA T4 GPU / Apple M1 laptop CPU / the NRP Nautilus GPU cluster |

---

## Likely questions and answers

**Q: Why did deblurring make the mesh worse when the image looks sharper?**
I don't know yet, but I have hypotheses. (1) The network was trained on GoPro/REDS-type blur, not small rotational shake on a phone, so it may invent texture that isn't consistent from view to view. (2) Multi-view stereo needs the **same** point to look the same in every image. Restoring each frame independently breaks that consistency even if every frame looks sharper. (3) At 5 ms the blur was mild, so there was little to gain and some risk. The fixed-pose result says the harm comes from the pixels, not from pose estimation. Gyro-guided RL is the test of whether a physically correct blur kernel does better.

**Q: Is a 0.25 mm difference significant?**
Not yet established. The repeat run of the original differed by 0.07 mm, so the effect is about 3–4× the repeat noise, but that is one capture. The held-out plan repeats captures to measure variance.

**Q: Why fixed poses vs. re-estimated poses?**
Fixed poses isolate the effect of the pixels on the surface. Re-estimated poses show the end-to-end effect, including whether restoration helps or hurts registration. Both matter: a robot pipeline would re-estimate.

**Q: Why OpenMVS over Gaussian splatting?**
On the laptop, OpenMVS got 0.77 mm versus 2.85 mm (2DGS) and 11.7 mm (3DGS, which only covered 47% of the board), and it runs in about 5 minutes on a CPU. It also recovered the box dimensions within 1.6 mm. Splats render nicely but produce floaters and folds when meshed (backup slides 11–12).

**Q: Why does 25 ms fail so badly?**
At the same hand speed, a 5× longer exposure means about 5× more blur. Weak features produce bad or missing depth, which shows up as stray surfaces. RMS is computed only where a surface exists, which is why I report coverage (60%) next to error.

**Q: Why not just turn on a light / use a tripod?**
The target is real handheld, casual capture (and robots moving through dim spaces). The question is how much image processing can make up for poor conditions.

**Q: Doesn't the iPhone already denoise?**
Yes, and that's a main risk (backup slide 10). The ISP and H.264 compression make noise blotchy and spatially correlated rather than Poisson. That's why I calibrate (α, σ²) per ISO from dark/flat frames and use a correlated-noise BM3D variant. Using RAW capture is a possible fallback.

**Q: Denoise first or deblur first?**
Open question. Deblurring amplifies noise, so denoise→deblur is the usual choice, but denoising can wipe out edges the deblurrer needs. Cascade order is on the list of things to test.

**Q: How do you control camera speed between passes?**
I compute angular speed from the 100 Hz gyro log and match passes on it. The shake test had 2,107 samples at 100.35 Hz with no gaps.

**Q: How do you get metric scale?**
From the ArUco board with 42 mm markers. On the can, recovered marker size was 42.11–42.37 mm, so scale error is under 1%.

**Q: Are you overfitting the restoration choice?**
No. Settings are chosen on development captures and frozen before scoring the held-out captures.

**Q: Why not fine-tune the networks?**
It's a stretch goal: fine-tune on noise rendered through the splat. Pretrained models first give a fair baseline.

**Q: What would count as success?**
A clear, repeatable paired result: restoration either reduces CAD surface error (for example, better F-score at 2 mm on a measured hole or rim) at some shutter setting, or it reliably doesn't. A negative result with error bars still tells a robot pipeline something useful.

**Q: Individual project. What's the biggest risk to Dec 5?**
Capture time and repeatability: about 8,000 frames with locked focus and exposure, and same-GPU reruns for the splat comparison. OpenMVS on CPU keeps the main comparison cheap.
