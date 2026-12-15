# yunet_crops.py <images dir> <labels dir> <out dir> <H> <W>
#
# The pictures the face detector is calibrated and checked on: what it will
# be given on a recorder, the top of a person's box, cut from the COCO128
# pictures of <images dir> by their labelled persons (<labels dir>, YOLO
# format, class 0), scaled to the network's W x H and written as .npy (H x W
# x 3, R, G, B uint8; compile.py takes those as they are). A person shorter
# than MIN_H pixels is left out: its face would be a few pixels.
#
# The crop (head_crop) is a square on the box's top centre, as wide as the
# person (at least a third and at most all of its height, so a standing
# person gives head and shoulders, a close one the head and chest), starting
# a twentieth of that above the box; moved inside the picture where it
# overlaps an edge.
import glob
import os
import sys

import cv2
import numpy as np

MIN_H = 64


def head_crop(x1, y1, x2, y2, iw, ih):
    """The square (x, y, side) cut from a person's box x1..x2, y1..y2 in an iw x ih picture."""
    w, h = x2 - x1, y2 - y1
    side = min(max(w, h / 3), h, iw, ih)
    x = (x1 + x2) / 2 - side / 2
    y = y1 - side / 20
    x = min(max(x, 0), iw - side)
    y = min(max(y, 0), ih - side)
    return int(round(x)), int(round(y)), int(round(side))


def crops(img_dir, label_dir, H, W):
    """[(name, R, G, B H x W x 3 uint8)] for every person in the pictures, in order."""
    out = []
    for p in sorted(glob.glob(os.path.join(img_dir, '*.jpg'))):
        lab = os.path.join(label_dir, os.path.basename(p)[:-4] + '.txt')
        if not os.path.exists(lab):
            continue
        im = cv2.imread(p)
        ih, iw = im.shape[:2]
        for k, line in enumerate(open(lab)):
            c, cx, cy, w, h = map(float, line.split())
            if int(c) != 0 or h * ih < MIN_H:
                continue
            x, y, s = head_crop((cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih, iw, ih)
            if s < 16:
                continue
            c_ = cv2.resize(im[y:y + s, x:x + s], (W, H), interpolation=cv2.INTER_AREA)
            out.append((f'{os.path.basename(p)[:-4]}_{k}', np.ascontiguousarray(c_[:, :, ::-1])))
    return out


if __name__ == '__main__':
    img_dir, label_dir, out, H, W = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    os.makedirs(out, exist_ok=True)
    cs = crops(img_dir, label_dir, H, W)
    for name, c in cs:
        np.save(os.path.join(out, name + '.npy'), c)
    print(f'{out}: {len(cs)} person crops at {W}x{H}')
