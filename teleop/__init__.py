import os

os.environ.setdefault("MUJOCO_GL", "egl")   # offscreen rendering on the NVIDIA GPU; GLFW falls back to the slow iGPU
