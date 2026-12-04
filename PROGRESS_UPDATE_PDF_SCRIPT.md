# Sharp Meshes from Shaky Cameras

Diego Williams · ECE 253 · Speaker notes for Sharp Meshes – Progress Update-3.pdf

Eight-minute rehearsal clock. Start the pipeline at **2:00**, the first result at **3:30**, and next steps at **7:20**. Italics are cues for where to point.

## 1. Sharp Meshes from Shaky Cameras · 0:00–0:20 · 20 seconds

Hi, I’m Diego Williams. My project is called *Sharp Meshes from Shaky Cameras*. I’m looking at two problems with handheld phone video, motion blur and low-light noise, and asking how much they affect the shape of the objects and scenes we reconstruct in 3D.

## 2. Objective · 0:20–0:55 · 35 seconds

Does restoring the frames first give us a more accurate mesh? That matters for robotics because the mesh is what a simulated hand touches.

*Point to the two numbers.* At the same camera speed, leaving the shutter open longer improves the signal-to-noise ratio by 15 decibels in this example. But blur grows from 1.4 to 47 pixels. In the table, my main measure is mesh accuracy in millimeters. I also check the camera poses and image quality. Grasp success is a stretch goal.

## 3. A1 — Motion blur · 0:55–1:30 · 35 seconds

When the camera moves during an exposure, a point that should look sharp turns into a streak. In the equation, the kernel, k, describes that streak. A smeared corner is harder to match across views, and a thin gap like a mug handle can close up in the mesh.

At the bottom are two ways to handle that. The first uses gyro readings to estimate the blur and undo it with Richardson–Lucy. The second uses a pretrained network called NAFNet. The gyro approach has a limitation. It measures rotation and can miss a sideways movement of the phone.

## 4. A2 — Low-light noise · 1:30–2:00 · 30 seconds

In a dim room, the phone raises its ISO and you see more grain. The model on the left accounts for noise from photon arrival and from reading the sensor. That grain changes across views, so reconstruction can turn it into bumps or floating surfaces.

I’ll compare a calibrated denoiser, GAT plus BM3D, with NAFNet trained on smartphone noise. The risk with either one is smoothing away texture that helps match the frames.

## 5. System pipeline · 2:00–3:05 · 65 seconds

*Trace the arrows from Phone capture to Evaluate.* I start with one phone pass. I record the video, gyro readings, and the shutter time and ISO for each frame. I keep the originals as a baseline. A1 and A2 are the restoration options for copies of those frames.

Next is poses. COLMAP finds the same detail in several frames and uses those matches to estimate where the phone was and which way it pointed. At the surface step, OpenMVS uses those views to estimate depth and build a mesh. I also compare surfaces from two Gaussian splatting methods.

The printed squares on the board are 42 millimeters wide. That known length lets me put each mesh on a physical scale. At the last box, I can compare the original and restored versions of the same capture. Did the images get clearer? Did the camera poses change? And how close is the reconstructed surface to the one I measured?

## 6. Datasets · 3:05–3:30 · 25 seconds

On the left are the public datasets. GoPro and SIDD provide examples of blur and noise. YCB and ScanNet++ provide geometry references. On the right are my iPhone captures of a laptop, a soup can, and a pasta box. The trace below is from the laptop shake test. The gyro had no gaps, and all 630 recorded frames matched their camera metadata.

## 7. Sharper frames, but a worse surface · 3:30–4:20 · 50 seconds

*Point to the two crops.* This is the fastest-moving frame from the laptop pass. The original is on the left. After NAFNet deblurring, the lettering on the right is easier to read.

Now look at board RMS. That’s the root-mean-square distance from the reconstructed board to a flat plane. Lower is better. The original scored 0.77 millimeters. With the camera poses held fixed, deblurring raised that to 1.02. When I estimated the poses again, it was 0.97. All 63 frames used for reconstruction registered each time. The quarter-millimeter increase is larger than the 0.07 difference between the original runs, although this is still one capture.

## 8. Poses survive the dark · 4:20–5:00 · 40 seconds

These are top-down error maps of the board around the soup can. The dashed circle is where the can sat. The colors show how far the reconstructed board sits above or below its plane. The first panel is the bright reference. The next four are dim captures with longer exposures.

In the table, reprojection error stays near 0.8 pixels across the dim passes. Even at 25 milliseconds, the 42-millimeter marker measures 42.28. But board error rises from about 1.3 millimeters at the middle exposures to 6.33 on the far right.

## 9. Which surface method can measure the effect? · 5:00–5:35 · 35 seconds

These maps use the same laptop capture. Now what changes is the reconstruction method. At the top left, OpenMVS recovers the whole board with 0.77 millimeters of error. At the top right, 2D Gaussian splatting also covers the board, at 2.85 millimeters. The bottom row shows 3D Gaussian splatting before and after filtering by opacity. Both leave large gaps. OpenMVS gives me the lowest error and full board coverage here. On the next slide you can see what those numbers look like in 3D.

## 10. What the three meshes look like · 5:35–6:00 · 25 seconds

*Start with the photo, then follow the three gray meshes.* The laptop sits on a flat board with printed squares. OpenMVS leaves the board slightly bumpy. In the lower-left 2D splat mesh, the squares look like raised tiles, even though they’re just ink. In the lower-right 3D splat mesh, there’s a hole in the screen and pieces floating off to the right.

## 11. Can height across exposures · 6:00–6:30 · 30 seconds

Each column is an OpenMVS mesh from a different exposure. The outline is the measured can. Orange shows where the mesh sticks outside it, and blue shows where it falls inside.

*Follow the top rim across the row.* The can is 111.8 millimeters tall. Through 16.7 milliseconds, each estimate is within 1.2 millimeters. At 25 milliseconds, the mesh is 18.5 millimeters too tall. Diameter reads a little wide even in the bright reference.

## 12. Box height across exposures · 6:30–6:55 · 25 seconds

Same OpenMVS method and color scale, this time for a pasta box that’s 188 millimeters tall. Follow the top edge against the outline. On the far left, the mesh is only a tenth of a millimeter short. On the far right, it’s 5.8 millimeters too tall. Those last two captures were bright and blurred. Width and depth stayed within about two millimeters.

## 13. The can and box across the three backends · 6:55–7:20 · 25 seconds

The top row is the can and the bottom row is the box. Now each column is a different reconstruction method. Read across from the photo to OpenMVS, then 2D and 3D splatting. Look at the board around each object. OpenMVS keeps it closest to flat in both cases. In the splat meshes, you can see folds and extra surfaces around the objects.

## 14. Next steps · 7:20–8:00 · 40 seconds

*Move left to right through the four boxes.* First, I’ll lock the camera settings and collect objects with known dimensions, along with calibration frames for noise. Then I’ll finish the restoration methods and test both orders, denoising first and deblurring first.

In the held-out sweep, I’ll reconstruct the original and restored frames at each shutter setting and compare the meshes to the CAD models. I’ll finish with fixed-pose reruns so I can isolate what changing the pixels did. That brings me back to the opening question. When does restoring a phone capture actually give us a more accurate surface? Thank you.
