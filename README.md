# L2BT - MVTec AD 2

L2BT, trained on MVTec AD 2 with two backbones (DINOv2 ViT-B/14 and DINOv3 ViT-B/16).

- same preprocessing for all classes: full resolution and crop 1036 (dinov2) / 1024 (dinov3)
- test images are split into tiles of the same size, then the anomaly map is computed on the whole image
- image score = mean of the top 0.1% of the map
- 50 epochs, Adam, lr 1e-4, batch 4, seed 42
- threshold for SegF1/ClassF1 = validation mean + 3 std

## How to run

```bash
bash src/pipeline/run.sh status

nohup bash src/pipeline/run.sh dinov2 can > runs/dinov2_can.log 2>&1 &

PYTHONPATH=src python -m pipeline.evaluate

bash src/pipeline/run.sh dinov2 can private

bash src/pipeline/run.sh dinov2 submit
```

Results are in `runs/RESULTS.md` and one `results.json` per class.
