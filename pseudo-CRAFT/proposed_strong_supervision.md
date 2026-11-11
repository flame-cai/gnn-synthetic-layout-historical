ou would train CRAFT as a character-center heatmap regressor. Each training example consists of:
1. An RGB image patch.
2. A target heatmap generated from reviewed character centers.
3. A mask identifying where the annotations are complete and trustworthy.
Transcriptions, character classes, character boxes, and affinity labels are unnecessary for this initial recipe. The graph supplies the centers, local spacing, and review boundaries.

This is a proposed baseline to implement and validate—not an existing training feature in the repository.

A practical annotation format would be a JSON file alongside each page image:
{
  "image": "images_resized/page_001.jpg",
  "image_size_wh": [1200, 1600],
  "coordinate_space": "image_pixels",
  "lines": [
    {
      "line_id": "line_17",
      "centers_complete_and_reviewed": true,
      "supervised_polygon": [
        [80, 60], [200, 60], [200, 100], [80, 100]
      ],
      "centers_xy": [
        [100, 80],
        [140, 80],
        [180, 80]
      ]
    }
  ]
}

Here:
- centers_xy contains the intended character centers, including manually added points and automatic points the annotator has accepted.
- supervised_polygon encloses an area where those centers are exhaustive: another unannotated character should not exist inside it.
- Areas outside reviewed polygons remain unknown and are ignored by the loss.
- Coordinates refer to the exact image named in image.
The polygon establishes where background labels are safe. It is not a character segmentation mask. It must avoid neighboring unreviewed lines and include all reviewed centers.

For the first experiment, I would exclude incomplete lines. Partial point annotations can be added later, but they must not imply that every unmarked location is background.

The dataloader would sample image patches, for example 640×640 pixels, and return:
Tensor	Batch shape	Meaning
images	[B, 3, 640, 640]	Normalized RGB patches
region_targets	[B, 1, 320, 320]	Gaussian character-center targets
valid_masks	[B, 1, 320, 320]	1 where supervision is valid, 0 elsewhere


Images and targets are float32. The mask can also be float32, initially containing only zero and one.

Normalize RGB pixels after scaling them to [0,1]:
mean = [0.485, 0.456, 0.406]std  = [0.229, 0.224, 0.225]


You can generate the target maps during loading; storing them as image files is unnecessary.

To turn points into targets, transform the points and reviewed polygons using exactly the same crop, resize, and rotation applied to the image.

For a crop beginning at \((x_0,y_0)\), resized by factors \(s_x,s_y\), a point reaches the half-resolution output grid at:
\[
u_i=\frac{s_x(x_i-x_0)}{2},
\qquad
v_i=\frac{s_y(y_i-y_0)}{2}.
\]
Keep these coordinates as floating-point values.

Around each transformed center, render a Gaussian:
\[
G_i(u,v)=
\exp\left(
-\frac{(u-u_i)^2+(v-v_i)^2}{2\sigma_i^2}
\right).
\]
Combine them using a pixelwise maximum:
\[
G(u,v)=\max_i G_i(u,v).
\]
You can truncate each Gaussian at approximately \(3\sigma_i\), leaving the rest of the map zero.

For an initial implementation, an isotropic Gaussian is sufficient. You are teaching where a center should appear, rather than requiring the target to cover all the character’s ink.

A reasonable starting heuristic is:
\[
\sigma_i=0.2\,d_i,
\]
where \(d_i\) is a robust local character spacing measured in output-grid pixels. This multiplier is an experimental starting value.

Use neighboring centers on the same line, excluding long word gaps and graph shortcuts. Fall back to the line median, then an appropriate page/text-size estimate. Isolated characters need a fallback because they have no neighboring spacing.

For the JSON example, suppose the crop starts at (0,0) and is not resized:
Image-space center	Target-map center
(100,80)	(50,40)
(140,80)	(70,40)
(180,80)	(90,40)


The output-space spacing is 20 pixels, giving an initial \(\sigma=4\) pixels.

The supervision mask is as important as the Gaussian map.

Rasterize the transformed reviewed polygon onto the output grid:
- Inside a trustworthy reviewed area, set M=1.
- Outside it, set M=0.
- Set padding, uncertain boundaries, and unreviewed neighboring text to zero.
Within the reviewed area, the Gaussian target teaches both the centers and the lower scores between them. Outside it, predictions receive no supervision.

For example, a CRAFT prediction on an unreviewed neighboring line should contribute zero loss, even if your generated target array happens to contain zeros there.

For an incomplete line, either exclude it initially or supervise only small trusted positive neighborhoods. Do not create background supervision across that whole line. Positive-only examples should be mixed with complete examples containing valid negatives; otherwise consistently high predictions can satisfy the positive constraints.

The model receives only the images. The target and mask enter the loss:
scores = model(images)                    # [B, 320, 320, 2]pred_region = scores[..., 0].unsqueeze(1)   # [B, 1, 320, 320]


That matches this application’s CRAFT return interface.

Keep its raw output; do not add sigmoid. The affinity channel receives no supervised loss.

I would use masked squared error with hard-negative selection to prevent background pixels dominating. A concrete guarded version is:
def region_loss(pred, target, mask):    error = (pred.float() - target.float()).square()    losses = []    for e, g, m in zip(error, target, mask):        valid = m > 0        positive = valid & (g > 0.1)        negative = valid & ~positive        npos = int(positive.sum().item())        nneg = int(negative.sum().item())        k = min(nneg, 3 * npos if npos else 256)        if npos + k == 0:            continue        positive_error = e[positive].sum()        negative_error = e[negative].topk(k).values.sum()        losses.append((positive_error + negative_error) / (npos + k))    return torch.stack(losses).mean() if losses else pred.sum() * 0.0


The 0.1 cutoff partitions pixels for mining; squared error still uses the continuous Gaussian values. The negative-only fallback handles reviewed blank patches, while all-ignored samples contribute zero.

The training step is then conventional:
optimizer.zero_grad(set_to_none=True)scores = model(images)pred_region = scores[..., 0].unsqueeze(1)loss = region_loss(pred_region, region_targets, valid_masks)loss.backward()optimizer.step()


For optimization, I would begin by loading the existing checkpoint, freezing the backbone, and training the decoder/head with Adam around 1e-4. Keep pretrained BatchNorm running statistics fixed for small batches. Subsequently test unfreezing later backbone layers at approximately 1e-5. These are starting settings as to select through validation. 

One coordinate trap matters when exporting existing annotations: saved graph coordinates are already in heatmap space. Convert them to the named image’s coordinate system before applying the crop transformation; the app’s save conversion halves image-space coordinates.

At inference, the interface stays unchanged: image → region heatmap → peak extraction → nodes → GNN. Select checkpoints using held-out point localization precision/recall and missed/extra nodes, followed by downstream line/OCR checks—not training loss or count agreement alone.

In the future, we can also change the GUI to allow user to mark character Quadrilaterals instead of adding a node as a point (the node will be the centroid of the drawn quadrilateral). This can help with strong supervised finetuning. We do this CRAFT can be finetuned using Character/Grapheme Cluster quadrilaterals. The user will connect the centroid nodes of such grapheme cluster quadrilaterals to define the word (tex-line in our case). This way, we wont need to heuristically determine the size of the gaussion of the nodes which user has manually added.

For strong supervision, keep in mind that we want the finetuning to be fast and use less VRAM. 

We should ensure and verify that this strong supervised finetuning does not detereorate performance using metrics (number of detect nodes - number of grapheme clusters in Ground truth transcript), Object Level Metrics, and Downstream metrics TextEdit and Page CER.

