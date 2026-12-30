"""可选 Tello 图传与控制。仅在显式选择 Tello 输入时导入设备依赖。"""

from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic

from follow import Command


class TelloLink:
    def __init__(self, allow_flight=False):
        self.allow_flight = allow_flight
        self.drone = None
        self.flying = False  # 本进程是否已请求起飞，并非高度遥测
        self.ready_at = 0.0
        self.frames = Queue(maxsize=1)
        self.stop = Event()
        self.lock = Lock()
        self.expires = 0.0
        self.failure = None

    def open(self):
        try:
            import av
            import tellopy
        except ImportError as exc:
            raise RuntimeError("无法导入图传依赖，请在当前环境执行 python -m pip install -r requirements.txt。") from exc

        self.drone = tellopy.Tello()
        self.drone.connect()
        self.drone.wait_for_connection(60.0)
        Thread(target=self._receive, args=(av,), daemon=True).start()
        if self.allow_flight:
            Thread(target=self._guard, daemon=True).start()

    def _receive(self, av):
        try:
            with av.open(self.drone.get_video_stream()) as stream:
                for frame in stream.decode(video=0):
                    if self.stop.is_set():
                        return
                    item = (monotonic(), frame.to_ndarray(format="bgr24"))
                    try:
                        self.frames.get_nowait()
                    except Empty:
                        pass
                    self.frames.put_nowait(item)
            self.failure = RuntimeError("图传流已结束")
        except Exception as exc:
            self.failure = exc

    def read(self):
        deadline = monotonic() + (2 if self.flying else 20)
        while monotonic() < deadline:
            if self.failure is not None:
                raise RuntimeError("Tello 图传或通信中断") from self.failure
            try:
                return self.frames.get(timeout=0.1)
            except Empty:
                continue
        raise TimeoutError("等待 Tello 新画面超时")

    def request_takeoff(self, stamp):
        """连接、收帧及点选都不会调用此方法。仅处理已允许飞行时的手动按键。"""
        if not self.allow_flight or self.flying or monotonic() - stamp > 0.5:
            return False
        if self.failure is not None:
            return False
        self.flying = True
        self.ready_at = monotonic() + 3.0
        self.drone.takeoff()
        return True

    def _set(self, command):
        self.drone.set_yaw(command.yaw)
        self.drone.set_throttle(command.throttle)
        self.drone.set_pitch(command.pitch)

    def update(self, stamp, command):
        if not self.flying:
            return
        with self.lock:
            now = monotonic()
            if now < self.ready_at or now - stamp > 0.5 or self.failure is not None:
                command = Command()
            self._set(command)
            self.expires = stamp + 0.5 if command != Command() else 0.0

    def _guard(self):
        # 主循环阻塞时也停止沿用上一次运动量。
        try:
            while not self.stop.wait(0.05):
                with self.lock:
                    if self.expires and monotonic() >= self.expires:
                        self._set(Command())
                        self.expires = 0.0
        except Exception as exc:
            self.failure = exc

    def close(self):
        self.stop.set()
        if self.drone is None:
            return
        try:
            if self.flying:
                with self.lock:
                    self.expires = 0.0
                    self.flying = False
                    try:
                        self._set(Command())
                    finally:
                        self.drone.land()
                        print("已请求降落，请人工确认实际状态。")
        finally:
            self.drone.quit()
            self.drone = None
