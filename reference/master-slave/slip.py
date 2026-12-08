"""腕部相机看滑动: 相机和手刚性连在一起, 握住不滑时物体在画面里不动, 滑了就在动。

只看框里(物体上)的特征点: 框里必须只有物体, 不能有手指/手套/背景(背景在臂动时会移动)。
物体表面没有纹理(纯色光滑瓶子)时特征点太少, 状态是 no_texture: 这时检测不可靠, 不会报"没滑"。
"""
from __future__ import annotations

import numpy as np


class SlipDetector:
    """arm(灰度图) 取参照; 每来一帧 update(灰度图)。位移 = 框内特征点相对参照的中位位移(像素)。"""

    def __init__(self, roi, thr_px=3.0, n_consec=3, min_points=12, lost_ratio=0.4, max_points=80):
        self.roi = tuple(int(v) for v in roi)             # x, y, w, h
        self.thr, self.n_consec = float(thr_px), int(n_consec)
        self.min_points, self.lost_ratio, self.max_points = int(min_points), float(lost_ratio), int(max_points)
        self.state, self.count = "idle", 0
        self.prev = self.pts = self.start = None
        self.mag, self.d, self.n_start = 0.0, (0.0, 0.0), 0

    def arm(self, gray):
        import cv2
        x, y, w, h = self.roi
        mask = np.zeros(gray.shape[:2], np.uint8)
        mask[max(0, y):y + h, max(0, x):x + w] = 255
        p = cv2.goodFeaturesToTrack(gray, self.max_points, 0.01, 6, mask=mask)
        self.count, self.mag, self.d = 0, 0.0, (0.0, 0.0)
        if p is None or len(p) < self.min_points:
            self.state, self.prev, self.pts = "no_texture", None, None
            return False
        self.prev, self.pts = gray.copy(), p.astype(np.float32)
        self.start, self.n_start, self.state = p.reshape(-1, 2).copy(), len(p), "ok"
        return True

    def update(self, gray):
        import cv2
        if self.prev is None:
            return self.state
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        q, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, q, None, **lk)
        fb = np.linalg.norm((self.pts - back).reshape(-1, 2), axis=1)
        good = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.0)
        self.prev, self.pts, self.start = gray.copy(), q[good].reshape(-1, 1, 2), self.start[good]
        if len(self.pts) < max(self.min_points // 2, self.lost_ratio * self.n_start):
            self.state, self.prev = "lost", None
            return self.state
        d = np.median(self.pts.reshape(-1, 2) - self.start, axis=0)
        self.d, self.mag = (float(d[0]), float(d[1])), float(np.hypot(*d))
        self.count = self.count + 1 if self.mag > self.thr else 0
        self.state = "slip" if self.count >= self.n_consec else "ok"
        return self.state
