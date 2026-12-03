import numpy as np
from PIL import Image

from isaacgym import gymapi


class G1GifRecorder:
    def __init__(self, env, width=640, height=480, fps=15):
        if env.graphics_device_id < 0:
            raise RuntimeError(
                "Camera recording requires --render_offscreen with a GPU graphics device"
            )
        self.env = env
        self.width = width
        self.height = height
        self.fps = fps
        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = width
        self.camera_props.height = height
        self.camera = env.gym.create_camera_sensor(env.envs[0], self.camera_props)
        if self.camera < 0:
            raise RuntimeError("Isaac Gym could not create the video camera sensor")
        env.gym.set_camera_location(
            self.camera,
            env.envs[0],
            gymapi.Vec3(1.8, -3.2, 1.55),
            gymapi.Vec3(0.35, 0.0, 0.72),
        )
        self.sample_every = 1
        self.frame_step = 0
        self.frames = []

    def begin_episode(self, sample_period):
        self.sample_every = max(1, int(round(1.0 / (self.fps * sample_period))))
        self.frame_step = 0
        self.frames = []

    def capture(self):
        if self.frame_step % self.sample_every == 0:
            self.env.gym.step_graphics(self.env.sim)
            self.env.gym.render_all_camera_sensors(self.env.sim)
            image = self.env.gym.get_camera_image(
                self.env.sim,
                self.env.envs[0],
                self.camera,
                gymapi.IMAGE_COLOR,
            )
            frame = np.asarray(image)
            if frame.size != self.width * self.height * 4:
                raise RuntimeError(
                    "Camera returned {} values; expected {}".format(
                        frame.size, self.width * self.height * 4
                    )
                )
            frame = frame.reshape(self.height, self.width, 4)
            self.frames.append(Image.fromarray(frame[:, :, :3], mode="RGB"))
        self.frame_step += 1

    def save_episode(self, path):
        if not self.frames:
            raise RuntimeError("No camera frames were captured for {}".format(path))
        frame_duration_ms = max(1, int(round(1000.0 / self.fps)))
        self.frames[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=self.frames[1:],
            duration=frame_duration_ms,
            loop=0,
            optimize=True,
        )
        self.frames = []
