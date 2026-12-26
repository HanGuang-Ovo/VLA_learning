"""Read a Linux gamepad for BPX simulation, deployment or read-only monitoring.

This module intentionally uses the kernel ``input-event`` interface directly,
so the runtime does not need python-evdev or hidapi. It never sends robot commands.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import fcntl
import os
from pathlib import Path
import select
import struct
import sys
from threading import Event, Lock, Thread

import numpy as np
import numpy.typing as npt

# Linux evdev 事件以二进制结构返回，依次包含秒、微秒、事件类型、事件码和数值。
# EV_ABS 更新摇杆位置，EV_KEY 更新按键，EV_SYN 标记报告边界或队列溢出。
EV_KEY = 0x01
EV_ABS = 0x03
EV_SYN = 0x00
SYN_REPORT = 0
SYN_DROPPED = 3
EVENT_STRUCT = struct.Struct("llHHi")
ABS_INFO_STRUCT = struct.Struct("iiiiii")

# Linux 手柄的通用轴码和肩键码。SO-101 的世界轴映射由 sim/so101/control.py 指定。
ABS_X = 0
ABS_Y = 1
ABS_RX = 3
ABS_RY = 4
BTN_TL = 310
BTN_TR = 311
KEY_STATE_BYTES = 64


@dataclass(frozen=True)
class InputDevice:
    path: Path
    name: str
    vendor_id: int
    product_id: int
    physical_path: str

    @property
    def label(self) -> str:
        return (
            f"VID=0x{self.vendor_id:04X} PID=0x{self.product_id:04X}  "
            f"{self.name}  node={self.path} phys={self.physical_path}"
        )


@dataclass(frozen=True)
class AxisCalibration:
    minimum: int
    maximum: int
    flat: int

    def normalize(self, value: int, deadzone: float) -> float:
        """Map an asymmetric Linux axis range to [-1, 1] with a deadzone."""

        # 以驱动给出的最小值和最大值的中点为零，先把原始整数轴值映射到 [-1, 1]。
        center = 0.5 * (self.minimum + self.maximum)
        span = self.maximum - center if value >= center else center - self.minimum
        normalized = 0.0 if span <= 0.0 else (value - center) / span
        normalized = float(np.clip(normalized, -1.0, 1.0))

        # flat 是驱动建议的中心死区。取它和用户设置中较大的范围，过滤回中时的小抖动。
        hardware_deadzone = 0.0
        full_span = 0.5 * (self.maximum - self.minimum)
        if full_span > 0.0:
            hardware_deadzone = self.flat / full_span
        effective_deadzone = min(max(deadzone, hardware_deadzone), 0.99)
        magnitude = abs(normalized)
        if magnitude <= effective_deadzone:
            return 0.0
        # 把死区外的幅度重新铺满 [0, 1]，使刚越过死区时速度平滑地从零起步。
        scaled = (magnitude - effective_deadzone) / (1.0 - effective_deadzone)
        return float(np.copysign(scaled, normalized))


@dataclass(frozen=True)
class GamepadMapping:
    """Map Linux absolute axes to ``[vx, vy, wz]`` commands."""

    vx_axis: int = ABS_Y
    vy_axis: int = ABS_X
    wz_axis: int = ABS_RX
    vx_sign: float = -1.0
    vy_sign: float = -1.0
    wz_sign: float = -1.0

    @property
    def axes(self) -> tuple[int, int, int]:
        return (self.vx_axis, self.vy_axis, self.wz_axis)

    @property
    def signs(self) -> tuple[float, float, float]:
        return (self.vx_sign, self.vy_sign, self.wz_sign)


def _read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return default


def _read_hex_bitmap(path: Path) -> int:
    try:
        words = _read_text(path, "0").split()
        bits_per_word = struct.calcsize("L") * 8
        result = 0
        for word in words:
            result = (result << bits_per_word) | int(word, 16)
        return result
    except ValueError:
        return 0


def enumerate_gamepads() -> list[InputDevice]:
    """Return Linux input-event nodes that expose gamepad axes and buttons."""

    if not sys.platform.startswith("linux"):
        return []
    devices: list[InputDevice] = []
    event_directories = sorted(
        Path("/sys/class/input").glob("event*"),
        key=lambda item: int(item.name.removeprefix("event")),
    )
    for event_directory in event_directories:
        info_directory = event_directory / "device"
        # 读取 sysfs 的设备能力位图，按摇杆或方向键和游戏手柄按键筛选候选设备。
        event_bits = _read_hex_bitmap(info_directory / "capabilities/ev")
        key_bits = _read_hex_bitmap(info_directory / "capabilities/key")
        abs_bits = _read_hex_bitmap(info_directory / "capabilities/abs")
        has_absolute_axes = bool(event_bits & (1 << EV_ABS))
        has_stick_or_dpad = any(abs_bits & (1 << code) for code in (0, 1, 3, 4, 16, 17))
        has_gamepad_button = any(key_bits & (1 << code) for code in range(288, 319))
        if not (has_absolute_axes and has_stick_or_dpad and has_gamepad_button):
            continue
        devices.append(
            InputDevice(
                path=Path("/dev/input") / event_directory.name,
                name=_read_text(info_directory / "name", "unknown device"),
                vendor_id=int(_read_text(info_directory / "id/vendor", "0"), 16),
                product_id=int(_read_text(info_directory / "id/product", "0"), 16),
                physical_path=_read_text(info_directory / "phys", "-"),
            )
        )
    return devices


def select_gamepad(device_path: Path | None, index: int | None) -> InputDevice:
    """Resolve an explicit event path or one of the discovered gamepads."""

    devices = enumerate_gamepads()
    if device_path is not None:
        requested = device_path.expanduser().resolve()
        return next(
            (device for device in devices if device.path.resolve() == requested),
            InputDevice(requested, "specified input device", 0, 0, "-"),
        )
    if not devices:
        raise RuntimeError(
            "没有找到 Linux input 游戏手柄；请连接手柄，或用 --gamepad-device /dev/input/eventN 显式指定"
        )
    if index is not None:
        if not 0 <= index < len(devices):
            raise ValueError(f"gamepad index {index} 超出范围 0..{len(devices) - 1}")
        return devices[index]
    if len(devices) > 1:
        choices = "\n".join(f"  [{i}] {device.label}" for i, device in enumerate(devices))
        raise RuntimeError(f"找到多个手柄，请用 --gamepad-index 选择：\n{choices}")
    return devices[0]


def _ioc_read(number: int, size: int) -> int:
    # 为输入设备拼出 Linux 的 _IOR('E', number, size) 请求码，用来读取内核状态。
    return (2 << 30) | (size << 16) | (ord("E") << 8) | number


def _read_axis_info(file_descriptor: int, axis: int) -> tuple[int, AxisCalibration]:
    buffer = bytearray(ABS_INFO_STRUCT.size)
    try:
        fcntl.ioctl(file_descriptor, _ioc_read(0x40 + axis, len(buffer)), buffer, True)
    except OSError as exc:
        raise ValueError(f"手柄不支持 ABS 轴 {axis}") from exc
    value, minimum, maximum, _fuzz, flat, _resolution = ABS_INFO_STRUCT.unpack(buffer)
    if maximum <= minimum:
        raise ValueError(f"手柄 ABS 轴 {axis} 的范围无效：[{minimum}, {maximum}]")
    return value, AxisCalibration(minimum=minimum, maximum=maximum, flat=flat)


def _read_pressed_buttons(file_descriptor: int) -> dict[int, bool]:
    buffer = bytearray(KEY_STATE_BYTES)
    fcntl.ioctl(file_descriptor, _ioc_read(0x18, len(buffer)), buffer, True)
    return {
        byte_index * 8 + bit: True
        for byte_index, value in enumerate(buffer)
        for bit in range(8)
        if value & (1 << bit)
    }


class GamepadCommandSource:
    """Drain evdev in a background thread and sample it from the control loop."""

    def __init__(
        self,
        device: InputDevice,
        maximum_command: tuple[float, float, float],
        deadzone: float = 0.1,
        mapping: GamepadMapping | None = None,
        deadman_button: int | None = None,
        init_button: int | None = None,
    ):
        if not 0.0 <= deadzone < 1.0:
            raise ValueError("手柄死区必须在 [0, 1) 范围内")
        maximum = np.asarray(maximum_command, dtype=np.float32)
        if maximum.shape != (3,) or not np.all(np.isfinite(maximum)) or np.any(maximum < 0.0):
            raise ValueError("手柄最大速度必须是三个有限的非负数 [vx, vy, wz]")
        self.device = device
        self.maximum_command = maximum
        self.deadzone = deadzone
        self.mapping = mapping or GamepadMapping()
        self.deadman_button = deadman_button
        self.init_button = init_button
        self._file_descriptor: int | None = None
        # 读取线程持续消费 evdev，避免窗口渲染或保存视频时让内核输入队列积压。
        self._stop_reader = Event()
        self._state_lock = Lock()
        self._reader: Thread | None = None
        self._reader_error: Exception | None = None
        self._pending = b""
        # 后台线程维护原始轴值和按键状态，控制线程每帧取一次快照。
        # 单独保存按下边沿，以便控制线程接收两帧之间发生的短按。
        self._values: dict[int, int] = {}
        self._calibrations: dict[int, AxisCalibration] = {}
        self._buttons: dict[int, bool] = {}
        self._pressed_edges: set[int] = set()
        self._out_of_sync = False
        self._input_loss = False
        self._sampled_edges: set[int] = set()
        self._sampled_input_loss = False

    def _refresh_state(self, file_descriptor: int) -> None:
        # 打开设备及溢出恢复时，直接问内核当前的轴值和按键状态。
        # 快照里的按住状态不会转成新的按下事件，避免误触发复位或夹爪动作。
        for axis in set(self.mapping.axes):
            value, calibration = _read_axis_info(file_descriptor, axis)
            self._values[axis] = value
            self._calibrations[axis] = calibration
        self._buttons = _read_pressed_buttons(file_descriptor)

    def __enter__(self) -> "GamepadCommandSource":
        if self._file_descriptor is not None:
            raise RuntimeError("手柄 command source 已打开")
        if not sys.platform.startswith("linux"):
            raise RuntimeError("当前手柄 command source 仅支持 Linux input-event")
        for button in (self.deadman_button, self.init_button):
            if button is not None and not 0 <= button < KEY_STATE_BYTES * 8:
                raise ValueError(f"手柄按钮码必须在 0..{KEY_STATE_BYTES * 8 - 1} 范围内")
        try:
            self._file_descriptor = os.open(self.device.path, os.O_RDONLY | os.O_NONBLOCK)
            self._pending = b""
            self._pressed_edges.clear()
            self._out_of_sync = False
            self._input_loss = False
            self._sampled_edges.clear()
            self._sampled_input_loss = False
            self._reader_error = None
            self._stop_reader.clear()
            self._refresh_state(self._file_descriptor)
            self._reader = Thread(target=self._read_events, args=(self._file_descriptor,), name="gamepad-evdev")
            self._reader.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        # 先等读取线程退出，再关闭它所轮询的文件描述符。
        if self._reader is not None:
            self._stop_reader.set()
            if self._reader.ident is not None:
                self._reader.join()
            self._reader = None
        if self._file_descriptor is not None:
            os.close(self._file_descriptor)
            self._file_descriptor = None

    def _read_events(self, file_descriptor: int) -> None:
        try:
            poller = select.poll()
            poller.register(file_descriptor, select.POLLIN)
            while not self._stop_reader.is_set():
                # 设备空闲时用有超时的 poll 等待，关闭请求发出后线程仍能及时退出。
                if poller.poll(50):
                    with self._state_lock:
                        self._drain_events(file_descriptor)
        except Exception as error:
            with self._state_lock:
                self._reader_error = error

    def _drain_events(self, file_descriptor: int) -> None:
        reached_report = False
        while not self._stop_reader.is_set():
            try:
                packet = os.read(file_descriptor, EVENT_STRUCT.size * 64)
            except BlockingIOError:
                # 非阻塞读取在暂时没有数据时退出本轮，区分于读到 EOF 或设备断开。
                break
            except OSError as error:
                if error.errno == errno.ENODEV:
                    raise OSError(error.errno, f"手柄已断开：{self.device.path}") from error
                raise
            if not packet:
                raise OSError(f"手柄已断开：{self.device.path}")
            # 只解包完整事件，尾部剩余的字节留到下一批一起解析。
            self._pending += packet
            complete = len(self._pending) // EVENT_STRUCT.size * EVENT_STRUCT.size
            events, self._pending = self._pending[:complete], self._pending[complete:]
            for _seconds, _microseconds, event_type, code, value in EVENT_STRUCT.iter_unpack(events):
                if event_type == EV_SYN and code == SYN_DROPPED:
                    # 队列已丢失事件，旧轴值和按键边沿不再可靠。先找到下一条 SYN_REPORT。
                    self._out_of_sync = True
                    self._input_loss = True
                    self._pressed_edges.clear()
                    reached_report = False
                if self._out_of_sync:
                    reached_report |= event_type == EV_SYN and code == SYN_REPORT
                    continue
                if event_type == EV_ABS and code in self._values:
                    self._values[code] = value
                elif event_type == EV_KEY:
                    pressed = value != 0
                    # 仅记录从松开到按下的边沿，按住或驱动发出的重复事件不会重复触发。
                    if pressed and not self._buttons.get(code, False):
                        self._pressed_edges.add(code)
                    self._buttons[code] = pressed
        if self._out_of_sync and reached_report:
            # 排空这批残留事件后重新读取状态，恢复前丢弃的旧按键边沿不再补发。
            self._refresh_state(file_descriptor)
            self._out_of_sync = False

    def read(self) -> npt.NDArray[np.float32]:
        """Return the latest ``[vx, vy, wz]`` without blocking simulation."""

        if self._file_descriptor is None:
            raise RuntimeError("手柄 command source 尚未打开")
        with self._state_lock:
            if self._reader_error is not None:
                raise self._reader_error
            if self._input_loss:
                # 控制循环先收到一次溢出通知和零速度，随后才能继续使用同步后的输入。
                self._input_loss = False
                self._sampled_input_loss = True
                self._sampled_edges.clear()
                return np.zeros(3, dtype=np.float32)
            if self._out_of_sync:
                return np.zeros(3, dtype=np.float32)
            # 同一把锁内移动按键边沿并读取轴值，确保控制帧不会混用不同批次的输入。
            self._sampled_edges.update(self._pressed_edges)
            self._pressed_edges.clear()
            if self.deadman_button is not None and not self._buttons.get(self.deadman_button, False):
                return np.zeros(3, dtype=np.float32)
            axes = [(self._calibrations[axis], self._values[axis]) for axis in self.mapping.axes]
        # 离开锁后做归一化和速度缩放，让后台线程能继续读取新的输入事件。
        normalized = np.asarray(
            [calibration.normalize(value, self.deadzone) for calibration, value in axes],
            dtype=np.float32,
        )
        signs = np.asarray(self.mapping.signs, dtype=np.float32)
        return normalized * signs * self.maximum_command

    def consume_input_loss(self) -> bool:
        """Report a kernel event-queue overflow once after calling ``read``."""

        dropped = self._sampled_input_loss
        self._sampled_input_loss = False
        return dropped

    def consume_init_request(self) -> bool:
        """RB 每次由松开变为按下时返回一次 True。应在 ``read`` 之后调用。"""

        return self.init_button is not None and self.consume_button_press(self.init_button)

    def consume_button_press(self, button: int) -> bool:
        """Consume one rising edge for a Linux button code after calling ``read``."""

        if button not in self._sampled_edges:
            return False
        self._sampled_edges.remove(button)
        return True
