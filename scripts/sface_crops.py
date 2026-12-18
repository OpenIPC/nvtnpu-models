# sface_crops.py <yunet.onnx> <out dir> all|largest <picture.jpg>...
#
# The faces the recognizer (sface_export.py) is calibrated and checked on,
# found by OpenCV's YuNet (FaceDetectorYN, FP32, at the picture's own size)
# at score SCORE or more, aligned by align() to 112x112 and written as .npy
# (112 x 112 x 3, R, G, B uint8; compile.py takes those as they are):
#   all      every face at least MIN_W pixels wide, as <picture>_<face>.npy
#            (the COCO pictures: a few faces each, most of them small);
#   largest  the largest face, as <picture>.npy (a portrait, one person's
#            face named by its picture, as sface_eval.py's pairs name them).
#
# align() is the reference for the recorder: the similarity transform
# (rotation, one scale, shift; least squares, Umeyama's, no reflection) that
# takes YuNet's five landmarks -- right eye, left eye, nose tip, right and
# left mouth corner, in that order, "right" the person's, the one on the
# picture's left -- nearest to TEMPLATE, the ArcFace template SFace was
# trained on, then a bilinear warp to 112x112, pixels outside the picture
# black. It equals OpenCV's FaceRecognizerSF::alignCrop.
import os
import sys

import cv2
import numpy as np

TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]])
SCORE, MIN_W = 0.8, 32
PORTRAIT_SCORE = 0.6        # a portrait's one face: YuNet at a large picture's own size scores it lower


def similarity(src, dst=TEMPLATE):
    """The 2 x 3 matrix M of the similarity transform taking the points src
    nearest to dst: dst ~ M @ [x, y, 1]."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.diag([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / (s ** 2).sum(1).mean()
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = md - scale * R @ ms
    return M


def align(bgr, landmarks):
    """A face of a B, G, R picture, its five landmarks (5 x 2), as SFace's
    112 x 112 R, G, B uint8 input."""
    M = similarity(np.asarray(landmarks, np.float64).reshape(5, 2))
    return np.ascontiguousarray(cv2.warpAffine(bgr, M, (112, 112), flags=cv2.INTER_LINEAR)[:, :, ::-1])


def faces(yunet, path, min_w=MIN_W, score=SCORE):
    """[(face index, YuNet's row: x, y, w, h, 10 landmark coordinates, score)] of a picture."""
    im = cv2.imread(path)
    det = cv2.FaceDetectorYN.create(yunet, '', (im.shape[1], im.shape[0]), score)
    _, f = det.detect(im)
    if f is None:
        return im, []
    return im, [(k, r) for k, r in enumerate(f) if r[2] >= min_w]


if __name__ == '__main__':
    yunet, out, which, pics = sys.argv[1], sys.argv[2], sys.argv[3], sorted(sys.argv[4:])
    assert which in ('all', 'largest'), which
    os.makedirs(out, exist_ok=True)
    n = 0
    for p in pics:
        name = os.path.basename(p)[:-4]
        if which == 'largest':
            im, fs = faces(yunet, p, 0, PORTRAIT_SCORE)
            fs = sorted(fs, key=lambda f: -f[1][2] * f[1][3])[:1]
            for k, r in fs:
                np.save(os.path.join(out, name + '.npy'), align(im, r[4:14]))
        else:
            im, fs = faces(yunet, p)
            for k, r in fs:
                np.save(os.path.join(out, f'{name}_{k}.npy'), align(im, r[4:14]))
        n += len(fs)
    print(f'{out}: {n} faces at 112x112 from {len(pics)} pictures')
