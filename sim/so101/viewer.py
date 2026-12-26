"""An interactive MuJoCo window for teleoperation, replay and policy evaluation."""

from collections import deque
from contextlib import contextmanager
from math import atan2, degrees, hypot

import glfw
import mujoco
import numpy as np

from .env import CAMERA, CAMERAS, CUBE_SPAWN_HALF_RANGE, HEIGHT, JOINTS, WIDTH, WRIST_CAMERA


# 固定相机的外壳仅供窗口示意。沿相机局部 +Z 放在光心后方，尺寸和偏移均用米。
FRONT_CAMERA_PARTS = (
    (mujoco.mjtGeom.mjGEOM_BOX, np.array([0.036, 0.024, 0.018]), 0.026, (0.32, 0.38, 0.44, 1)),
    (mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.017, 0.006, 0.0]), 0.008, (0.07, 0.09, 0.12, 1)),
    (mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.012, 0.001, 0.0]), 0.002, (0.18, 0.56, 0.68, 1)),
)


def draw_front_camera(scene: mujoco.MjvScene, data: mujoco.MjData, camera_id: int) -> None:
    if scene.ngeom + len(FRONT_CAMERA_PARTS) > scene.maxgeom:
        return
    position = data.cam_xpos[camera_id]
    orientation = data.cam_xmat[camera_id]
    backward = orientation.reshape(3, 3)[:, 2]
    # 将外壳部件放入当前渲染场景的几何列表，位置由相机的世界位姿换算。
    for shape, size, offset, color in FRONT_CAMERA_PARTS:
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], shape, size, position + offset * backward,
            orientation, np.asarray(color, dtype=np.float32),
        )
        scene.ngeom += 1


class Viewer:
    def __init__(self, env, window, context):
        self.env = env
        self.window = window
        self.context = context
        self.scene = mujoco.MjvScene(env.model, maxgeom=1000)
        self.options = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.front_camera = env.model.camera(CAMERAS[CAMERA]).id
        # 小窗共用一个单独的渲染场景，主场景保留自由视角供鼠标回调使用。
        self.preview_scene = mujoco.MjvScene(env.model, maxgeom=1000)
        self.preview_cameras = []
        for key, label in ((CAMERA, "Front"), (WRIST_CAMERA, "Wrist")):
            camera_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERAS[key])
            if camera_id >= 0:
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                camera.fixedcamid = camera_id
                self.preview_cameras.append((label, camera))
        mujoco.mjv_defaultFreeCamera(env.model, self.camera)
        target = env.data.body("camera_target").xpos
        offset = env.data.cam_xpos[self.front_camera] - target
        x, y, z = offset
        # 自由视角向外拉远并绕开固定相机光轴，让桌面和相机外壳一起出现在初始画面中。
        self.camera.lookat[:] = target + 0.25 * offset
        self.camera.distance = 1.55 * hypot(x, y, z)
        self.front_azimuth = degrees(atan2(-y, -x))
        self.camera.azimuth = self.front_azimuth + 105
        self.camera.elevation = degrees(atan2(-z, hypot(x, y)))
        self.cursor = glfw.get_cursor_pos(window)
        glfw.set_cursor_pos_callback(window, self.move_camera)
        glfw.set_scroll_callback(window, self.zoom_camera)
        glfw.set_key_callback(window, self.camera_key)

    def camera_key(self, _window, key, _scancode, action, _mods) -> None:
        # F 只切换主视角。小窗各自绑定固定的相机 ID，腕部相机随机械臂一起移动。
        if key == glfw.KEY_F and action == glfw.PRESS:
            fixed = self.camera.type == mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE if fixed else mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera.fixedcamid = -1 if fixed else self.front_camera

    def move_camera(self, window, x, y) -> None:
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = (x, y)
        _, height = glfw.get_window_size(window)
        if height <= 0 or self.camera.type != mujoco.mjtCamera.mjCAMERA_FREE:
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            move = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            move = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        # 鼠标像素位移用窗口高度归一化，使不同窗口大小下的拖动手感接近。
        mujoco.mjv_moveCamera(self.env.model, move, dx / height, dy / height, self.scene, self.camera)

    def zoom_camera(self, _window, _xoffset, yoffset) -> None:
        if self.camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
            mujoco.mjv_moveCamera(
                self.env.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, 0.05 * yoffset, self.scene, self.camera
            )

    def is_running(self) -> bool:
        glfw.poll_events()
        return not glfw.window_should_close(self.window) and glfw.get_key(self.window, glfw.KEY_ESCAPE) != glfw.PRESS

    def preview_viewports(self, width: int, height: int):
        # frame buffer 的原点在左下角，按数据图像的宽高比从右向左布置两个小窗。
        margin = max(4, width // 96)
        preview_width = min(width // 5, height * WIDTH // (3 * HEIGHT))
        if preview_width < 48:
            return
        preview_height = preview_width * HEIGHT // WIDTH
        right = width - margin
        for label, camera in reversed(self.preview_cameras):
            left = right - preview_width
            yield label, camera, mujoco.MjrRect(left, margin, preview_width, preview_height)
            right = left - margin

    def draw_previews(self, width: int, height: int) -> None:
        for label, camera, viewport in self.preview_viewports(width, height):
            border = mujoco.MjrRect(viewport.left - 2, viewport.bottom - 2, viewport.width + 4, viewport.height + 4)
            # 直接绘制到主窗口的小视口，预览不会读回 RGB 或参与视频编码。
            mujoco.mjr_rectangle(border, 0.12, 0.16, 0.20, 1.0)
            mujoco.mjv_updateScene(
                self.env.model, self.env.data, self.options, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, self.preview_scene,
            )
            mujoco.mjr_render(viewport, self.preview_scene, self.context)
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_SHADOW, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport, label, "", self.context,
            )

    def draw_controls(self, width: int, height: int) -> None:
        pass

    def draw_main_scene_markers(self) -> None:
        if self.camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
            draw_front_camera(self.scene, self.env.data, self.front_camera)

    def sync(self) -> None:
        # 采集过程可能刚用过离屏渲染器，绘制窗口前重新绑定窗口自己的 OpenGL 上下文。
        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        mujoco.mjv_updateScene(
            self.env.model, self.env.data, self.options, None, self.camera,
            mujoco.mjtCatBit.mjCAT_ALL, self.scene,
        )
        self.draw_main_scene_markers()
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
        self.draw_previews(width, height)
        self.draw_controls(width, height)
        # 主画面、预览和控件都画到后缓冲，再一次交换到屏幕上。
        glfw.swap_buffers(self.window)


class PlacementViewer(Viewer):
    JOINT_HISTORY_STEPS = 300
    PLOTTED_JOINTS = JOINTS[:4]  # 交互面板只画前四个关节，策略与仿真仍使用完整动作。
    JOINT_TARGET_COLORS = ((0.35, 0.74, 1.0), (1.0, 0.67, 0.31))

    def __init__(self, env, window, context):
        super().__init__(env, window, context)
        # 从偏俯视的自由视角开始，方便点选夹爪周围的桌面。
        self.camera.lookat[:] = env.data.body("camera_target").xpos
        self.camera.azimuth = self.front_azimuth
        self.camera.elevation = -45
        self.camera.distance *= 0.8
        self.status = "Click the table to place the cube"
        self.can_start = True
        self.joint_history = deque(maxlen=self.JOINT_HISTORY_STEPS)
        self.joint_figures = [mujoco.MjvFigure() for _ in self.PLOTTED_JOINTS]
        for figure in self.joint_figures:
            figure.flg_legend = False
            figure.flg_extend = False
            figure.flg_barplot = True
            figure.gridsize[:] = (5, 3)
            figure.gridrgb[:] = (0.24, 0.30, 0.36)
            figure.figurergba[:] = (0.12, 0.16, 0.20, 1)
            figure.panergba[:] = (0.07, 0.10, 0.13, 1)
            figure.textrgb[:] = (0.91, 0.93, 0.96)
            # 颜色和绘制顺序让虚线在两条曲线重合时依然可见。
            figure.linergb[:2] = self.JOINT_TARGET_COLORS[::-1]
            figure.linewidth = 2
            figure.yformat = "%.1f"
            figure.minwidth = "-180.0"
        self.clear_joint_targets()
        self.request = None
        self.click_origin = None
        self.table_id = env.model.geom("table").id
        self.show_spawn_range = False
        # reset() 从初始关节位置采样。边框固定在桌面，移动积木也不会带动边框。
        center = env.model.qpos0[env.cube_qpos : env.cube_qpos + 2]
        corners_xy = center + CUBE_SPAWN_HALF_RANGE * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        table_top = env.data.geom("table").xpos[2] + env.model.geom("table").size[2]
        corners = np.column_stack((corners_xy, np.full(4, table_top + 0.0005)))
        # 每条边均分为 15 段，交替取 8 段作为白线，两端都落在角点上。
        points = np.linspace(corners, np.roll(corners, -1, axis=0), num=16, axis=1)
        self.spawn_range_dashes = points.reshape(-1, 2, 3)
        glfw.set_window_size_limits(window, 360, 270, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.set_mouse_button_callback(window, self.mouse_button)

    def move_camera(self, window, x, y) -> None:
        if self.click_origin is not None:
            if hypot(x - self.click_origin[0], y - self.click_origin[1]) < 4:
                self.cursor = (x, y)
                return
            self.click_origin = None
        super().move_camera(window, x, y)

    @staticmethod
    def buttons(height: int):
        return (
            mujoco.MjrRect(12, height - 44, 84, 32),
            mujoco.MjrRect(104, height - 44, 84, 32),
            mujoco.MjrRect(196, height - 44, 132, 32),
        )

    def draw_main_scene_markers(self) -> None:
        super().draw_main_scene_markers()
        if not self.show_spawn_range or self.scene.ngeom + len(self.spawn_range_dashes) > self.scene.maxgeom:
            return
        line = mujoco.mjtGeom.mjGEOM_LINE
        identity = np.eye(3).ravel()
        for start, end in self.spawn_range_dashes:
            geom = self.scene.geoms[self.scene.ngeom]
            mujoco.mjv_initGeom(geom, line, (0, 0, 0), start, identity, (1, 1, 1, 1))
            mujoco.mjv_connector(geom, line, 2, start, end)
            self.scene.ngeom += 1

    def draw_controls(self, width: int, height: int) -> None:
        font = mujoco.mjtFont.mjFONT_NORMAL
        start, reset, spawn_range = self.buttons(height)
        start_color = (0.12, 0.38, 0.29) if self.can_start else (0.19, 0.22, 0.25)
        mujoco.mjr_label(start, font, "Start", *start_color, 1, 1, 1, 1, self.context)
        mujoco.mjr_label(reset, font, "Reset", 0.19, 0.22, 0.25, 1, 1, 1, 1, self.context)
        label = "Hide Range" if self.show_spawn_range else "Show Range"
        mujoco.mjr_label(spawn_range, font, label, 0.19, 0.22, 0.25, 1, 1, 1, 1, self.context)
        status = mujoco.MjrRect(12, height - 80, min(320, width - 24), 28)
        mujoco.mjr_label(status, font, self.status, 0.12, 0.16, 0.20, 1, 1, 1, 1, self.context)
        panel = self.joint_targets_rect(width, height)
        if panel is not None:
            # 按窗口在 4:3 比例下可用的高度选择 MuJoCo 支持的字号。
            scale = min(300, min(width * 3 // 4, height) // 240 * 50)
            previous_scale = self.context.fontScale
            if scale != previous_scale:
                mujoco.mjr_changeFont(scale, self.context)
            try:
                self.draw_joint_targets(panel)
            finally:
                if scale != previous_scale:
                    mujoco.mjr_changeFont(previous_scale, self.context)

    def clear_joint_targets(self) -> None:
        self.joint_history.clear()
        for figure in self.joint_figures:
            figure.linepnt[:2] = 0
            figure.range[:] = ((0, 20), (-1, 1))

    def add_joint_targets(self, policy: np.ndarray, filtered: np.ndarray) -> None:
        self.joint_history.append(np.stack((policy, filtered)))
        angles = np.asarray(self.joint_history)
        last_step = self.env.steps
        steps = np.arange(last_step - len(angles) + 1, last_step + 1)
        x_min, x_max = max(0, last_step - self.JOINT_HISTORY_STEPS + 1), max(20, last_step)
        start, end = steps[:-1], steps[1:]
        # 两条曲线共用相同的采样点。虚线通过跳过部分线段绘制。
        dash_steps = max(1, round((x_max - x_min) / 80))
        dash = (start - 1) // dash_steps % 2 == 0
        for index, figure in enumerate(self.joint_figures):
            raw, target = angles[:, :, index].T
            self.set_plot_line(figure, 1, start, end, raw[:-1], raw[1:])
            self.set_plot_line(figure, 0, start[dash], end[dash], target[:-1][dash], target[1:][dash])
            figure.range[0] = (x_min, x_max)
            low, high = float(angles[:, :, index].min()), float(angles[:, :, index].max())
            padding = max(0.25, (high - low) * 0.1)
            figure.range[1] = (low - padding, high + padding)

    @staticmethod
    def set_plot_line(figure, line, start, end, start_angle, end_angle) -> None:
        # 每段由两个顶点组成，MuJoCo 以交错的 x、y 坐标读取它们。
        points = figure.linedata[line, :4 * len(start)]
        points[0::4] = start
        points[1::4] = start_angle
        points[2::4] = end
        points[3::4] = end_angle
        figure.linepnt[line] = 2 * len(start)

    @staticmethod
    def joint_targets_rect(width: int, height: int):
        if width < 640 or height < 480:
            return None
        return mujoco.MjrRect(12, 12, width * 36 // 100, height - 100)

    def draw_joint_targets(self, panel: mujoco.MjrRect) -> None:
        text_height = self.context.charHeight
        gap = max(3, text_height // 6)
        legend_height = text_height + 2 * gap
        # 共用横轴放在最后一张图，为刻度和轴标题预留高度。
        x_axis_height = 5 * text_height // 2
        count = len(self.joint_figures)
        plot_height = (panel.height - legend_height - x_axis_height - count * gap) // count

        mujoco.mjr_rectangle(panel, 0.07, 0.10, 0.13, 1)
        top = panel.bottom + panel.height
        left = panel.left
        for label, color in zip(("Policy (deg)", "Filtered (deg)"), self.JOINT_TARGET_COLORS):
            rect = mujoco.MjrRect(left, top - legend_height, panel.width // 2, legend_height)
            mujoco.mjr_label(rect, mujoco.mjtFont.mjFONT_NORMAL, label, 0.12, 0.16, 0.20, 1, *color, self.context)
            left += rect.width

        top -= legend_height + gap
        for index, (joint, figure) in enumerate(zip(self.PLOTTED_JOINTS, self.joint_figures)):
            figure.title = joint
            if self.joint_history:
                raw, target = self.joint_history[-1][:, index]
                title = f"{joint} | {raw:+.2f} / {target:+.2f}"
                if sum(self.context.charWidth[ord(char)] for char in title) <= panel.width - 2 * gap:
                    figure.title = title
            show_steps = index == count - 1
            figure.flg_ticklabel[:] = (show_steps, True)
            figure.xlabel = "Control step" if show_steps else ""
            height = plot_height + x_axis_height if show_steps else plot_height
            rect = mujoco.MjrRect(panel.left, top - height, panel.width, height)
            mujoco.mjr_figure(rect, figure, self.context)
            top -= height + gap

    def mouse_button(self, window, button, action, _mods) -> None:
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.PRESS:
            self.click_origin = (x, y)
            return
        origin, self.click_origin = self.click_origin, None
        if action != glfw.RELEASE or origin is None or hypot(x - origin[0], y - origin[1]) >= 4:
            return
        window_width, window_height = glfw.get_window_size(window)
        width, height = glfw.get_framebuffer_size(window)
        if min(window_width, window_height, width, height) <= 0:
            return
        # GLFW 坐标从左上角开始，MuJoCo 用从左下角开始的视口坐标。
        x = x / window_width * width
        y = (1 - y / window_height) * height

        def contains(rect):
            return rect.left <= x < rect.left + rect.width and rect.bottom <= y < rect.bottom + rect.height

        start, reset, spawn_range = self.buttons(height)
        panel = self.joint_targets_rect(width, height)
        if contains(spawn_range):
            self.show_spawn_range = not self.show_spawn_range
        elif contains(reset):
            self.request = "reset"
        elif self.can_start and self.request is None and contains(start):
            self.can_start = False
            self.request = "start"
        elif (
            self.can_start and self.request is None and y < height - 80
            and (panel is None or not contains(panel))
            and not any(contains(viewport) for _, _, viewport in self.preview_viewports(width, height))
        ):
            point = np.empty(3)
            geom_id, flex_id, skin_id = (np.empty(1, dtype=np.int32) for _ in range(3))
            body_id = mujoco.mjv_select(
                self.env.model, self.env.data, self.options, width / height, x / width, y / height,
                self.scene, point, geom_id, flex_id, skin_id,
            )
            if body_id >= 0 and geom_id[0] == self.table_id:
                self.env.place_cube(point[:2])


@contextmanager
def viewer_context(env, viewer_class=Viewer):
    # 窗口渲染和资源释放都在控制线程完成，先释放渲染资源，再销毁 GLFW 窗口。
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败，请在 Linux 桌面会话中运行窗口模式。")
    glfw.default_window_hints()
    window = glfw.create_window(960, 720, "SO-101 | MuJoCo", None, None)
    if window is None:
        raise RuntimeError("无法创建 MuJoCo 窗口。")
    try:
        glfw.set_window_aspect_ratio(window, 4, 3)
        glfw.make_context_current(window)
        context = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        try:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, context)
            viewer = viewer_class(env, window, context)
            viewer.sync()
            yield viewer
        finally:
            glfw.make_context_current(window)
            context.free()
    finally:
        glfw.destroy_window(window)
