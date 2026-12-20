import cv2, mujoco, numpy as np
from teleop.scene import ARMS


class View:
    """OpenCV window: scene view on top, both wrist cameras below. Mouse drags go to the source.
    view="operator": over-the-shoulder camera behind the arms, so world +x is screen right and +y is away from you (matches your hands).
    view="front": the dataset's front camera, which faces the arms, so left/right are mirrored."""

    def __init__(self, sess, src, title="vr_teleop", view="operator"):
        c = sess.cfg
        self.sess, self.src, self.title = sess, src, title
        self.opt = mujoco.MjvOption()
        self.big = mujoco.Renderer(sess.model, c["display"]["height"], c["display"]["width"])
        self.small = mujoco.Renderer(sess.model, 240, 320)
        self.big_h, self.last, self.btn = c["display"]["height"], None, None
        self.view = view
        self.cam = mujoco.MjvCamera()
        self.cam.type, self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, [0, 0.1, 0.85], 1.25, 90, -40
        cv2.namedWindow(title)
        cv2.setMouseCallback(title, lambda *a: self._mouse(src, *a))

    def _mouse(self, src, ev, x, y, flags, _):
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.btn, self.last = ev == cv2.EVENT_RBUTTONDOWN, (x, y)
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.last = None
        elif ev == cv2.EVENT_MOUSEMOVE and self.last is not None and y < self.big_h:
            k = -1 if self.view == "operator" else 1                      # sources define drags in the front view
            src.drag(k * (x - self.last[0]), k * (y - self.last[1]), self.btn)
            self.last = (x, y)

    def draw(self, lines):
        d = self.sess.data
        self.opt.geomgroup[4] = getattr(self.src, "show_ghost", False)          # hand markers: operator aid, front view only, never in the cameras/dataset
        self.big.update_scene(d, camera="front" if self.view == "front" else self.cam, scene_option=self.opt)
        top = self.big.render()
        row = []
        for a in ARMS:
            self.small.update_scene(d, camera=f"{a}/wrist")
            row.append(self.small.render())
        w = top.shape[1]
        rowimg = np.hstack(row)[:, :w]
        ws, right = row[0].shape[1], rowimg[:, : row[0].shape[1]]                 # left wrist | right wrist, 2 px white separators
        img = np.zeros((top.shape[0] + 2 + rowimg.shape[0], w + 2, 3), np.uint8)
        img[: top.shape[0], :w] = top
        img[-rowimg.shape[0]:, 2:] = rowimg
        if rowimg.shape[1] == 2 * ws:
            img[-rowimg.shape[0]:, 2 + ws - 1: 2 + ws + 1] = 255                  # between the two wrist frames
        cam = getattr(self.src, "preview", None)
        if cam is not None:                                   # webcam panel on the right, same height as the left column
            panel = np.zeros((img.shape[0], w, 3), np.uint8)
            panel[: cam.shape[0]] = cv2.cvtColor(cv2.resize(cam, (w, top.shape[0])), cv2.COLOR_BGR2RGB)
            img = np.hstack([img, panel])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        for i, s in enumerate(lines):
            cv2.putText(img, s, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.title, img)
        key = cv2.waitKey(1) & 0xFF
        return key != 27 and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1     # Esc or closed window

    def close(self):
        cv2.destroyAllWindows()
