Neural style transfer using OpenCV

### Green-screen compositing

The green-screen example replaces green pixels in a foreground image with a
background image. It uses a fixed green color range; it is a color-keying demo,
not a neural segmentation model. The background is resized to the foreground's
dimensions, so choose images with matching aspect ratios to avoid distortion.

From the repository root:

```sh
python -m pip install numpy opencv-python
python "Neural style transfer/Green screen effect.py" \
  --foreground "green screen.png" \
  --background "background.jpg" \
  --output "result.png"
```

The command writes the result without opening a GUI. Missing input files and
unwritable output files produce an error with a nonzero exit status.

Run the compositing and file-handling tests with:

```sh
python -m unittest discover -s tests -v
```
