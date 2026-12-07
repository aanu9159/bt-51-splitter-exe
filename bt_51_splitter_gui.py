import queue
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
import sounddevice as sd
from scipy.signal import butter, lfilter, lfilter_zi

SAMPLE_RATE = 48000
BLOCK_SIZE = 1024

FILTER_MODES = [
    "OFF",
    "LPF 80Hz",
    "HPF 80Hz",
    "LPF 120Hz",
    "HPF 120Hz",
    "HPF 250Hz",
    "BAND 100Hz-4kHz",
]

CHANNELS = ["FL", "FR", "SL", "SR", "Center", "Subwoofer"]


def build_filter(mode, fs=SAMPLE_RATE):
    if mode == "OFF":
        return None
    nyq = 0.5 * fs
    if mode == "LPF 80Hz":
        b, a = butter(2, min(80.0 / nyq, 0.99), btype="low")
    elif mode == "HPF 80Hz":
        b, a = butter(2, min(80.0 / nyq, 0.99), btype="high")
    elif mode == "LPF 120Hz":
        b, a = butter(2, min(120.0 / nyq, 0.99), btype="low")
    elif mode == "HPF 120Hz":
        b, a = butter(2, min(120.0 / nyq, 0.99), btype="high")
    elif mode == "HPF 250Hz":
        b, a = butter(2, min(250.0 / nyq, 0.99), btype="high")
    elif mode == "BAND 100Hz-4kHz":
        low = min(100.0 / nyq, 0.98)
        high = min(4000.0 / nyq, 0.99)
        b, a = butter(2, [low, high], btype="band")
    else:
        return None
    zi = lfilter_zi(b, a) * 0.0
    return (b, a, zi)


class BT51SplitterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("5.1 Dual-Bluetooth Channel & Frequency Splitter")
        self.root.geometry("820x580")

        self.running = False
        self.lock = threading.Lock()
        self.q_bt1 = queue.Queue(maxsize=30)
        self.q_bt2 = queue.Queue(maxsize=30)

        self.devices = sd.query_devices()
        self.in_devices = []
        self.out_devices = []
        for idx, dev in enumerate(self.devices):
            label = f"[{idx}] {dev['name']} (In:{dev['max_input_channels']} Out:{dev['max_output_channels']})"
            if dev["max_input_channels"] >= 6:
                self.in_devices.append((idx, label))
            if dev["max_output_channels"] >= 2:
                self.out_devices.append((idx, label))

        if not self.in_devices:
            for idx, dev in enumerate(self.devices):
                if dev["max_input_channels"] > 0:
                    self.in_devices.append((idx, f"[{idx}] {dev['name']}"))

        self.channel_modes = {ch: "OFF" for ch in CHANNELS}
        self.channel_filters = {ch: None for ch in CHANNELS}
        self.channel_buttons = {ch: {} for ch in CHANNELS}
        self.delay_buf_1 = np.zeros((0, 2), dtype=np.float32)
        self.delay_buf_2 = np.zeros((0, 2), dtype=np.float32)

        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        dev_frame = ttk.LabelFrame(self.root, text="Audio Devices")
        dev_frame.pack(fill="x", **pad)

        ttk.Label(dev_frame, text="5.1 Input:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.in_combo = ttk.Combobox(dev_frame, values=[x[1] for x in self.in_devices], state="readonly", width=78)
        if self.in_devices:
            self.in_combo.current(0)
        self.in_combo.grid(row=0, column=1, padx=6, pady=4)

        ttk.Label(dev_frame, text="BT1 (Surround):").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.bt1_combo = ttk.Combobox(dev_frame, values=[x[1] for x in self.out_devices], state="readonly", width=78)
        if self.out_devices:
            self.bt1_combo.current(0)
        self.bt1_combo.grid(row=1, column=1, padx=6, pady=4)

        ttk.Label(dev_frame, text="BT2 (Center+Sub):").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        self.bt2_combo = ttk.Combobox(dev_frame, values=[x[1] for x in self.out_devices], state="readonly", width=78)
        if len(self.out_devices) > 1:
            self.bt2_combo.current(1)
        elif self.out_devices:
            self.bt2_combo.current(0)
        self.bt2_combo.grid(row=2, column=1, padx=6, pady=4)

        flt_frame = ttk.LabelFrame(self.root, text="Per-Channel Frequency Filter Buttons")
        flt_frame.pack(fill="x", **pad)

        for row_idx, ch in enumerate(CHANNELS):
            ttk.Label(flt_frame, text=f"{ch}:", width=10, font=("Segoe UI", 9, "bold")).grid(
                row=row_idx, column=0, sticky="w", padx=6, pady=3
            )
            for col_idx, mode in enumerate(FILTER_MODES):
                btn = tk.Button(
                    flt_frame,
                    text=mode,
                    width=13,
                    relief="sunken" if mode == "OFF" else "raised",
                    bg="#cde8ff" if mode == "OFF" else "#f0f0f0",
                    command=lambda c=ch, m=mode: self.set_channel_filter(c, m),
                )
                btn.grid(row=row_idx, column=col_idx + 1, padx=2, pady=2)
                self.channel_buttons[ch][mode] = btn

        sync_frame = ttk.LabelFrame(self.root, text="Bluetooth Sync Delay (ms)")
        sync_frame.pack(fill="x", **pad)

        ttk.Label(sync_frame, text="BT1 Delay (ms):").grid(row=0, column=0, padx=6, pady=4)
        self.bt1_delay_var = tk.IntVar(value=0)
        tk.Scale(sync_frame, from_=0, to=300, orient="horizontal", variable=self.bt1_delay_var, length=240).grid(
            row=0, column=1, padx=4
        )

        ttk.Label(sync_frame, text="BT2 Delay (ms):").grid(row=0, column=2, padx=6, pady=4)
        self.bt2_delay_var = tk.IntVar(value=0)
        tk.Scale(sync_frame, from_=0, to=300, orient="horizontal", variable=self.bt2_delay_var, length=240).grid(
            row=0, column=3, padx=4
        )

        ctrl_frame = ttk.Frame(self.root)
        ctrl_frame.pack(fill="x", **pad)

        self.start_btn = ttk.Button(ctrl_frame, text="Start Routing", command=self.start)
        self.start_btn.pack(side="left", padx=6)

        self.stop_btn = ttk.Button(ctrl_frame, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        self.status_lbl = ttk.Label(ctrl_frame, text="Status: Stopped")
        self.status_lbl.pack(side="left", padx=12)

    def set_channel_filter(self, channel, mode):
        with self.lock:
            self.channel_modes[channel] = mode
            self.channel_filters[channel] = build_filter(mode, SAMPLE_RATE)

        for m, btn in self.channel_buttons[channel].items():
            if m == mode:
                btn.configure(relief="sunken", bg="#cde8ff")
            else:
                btn.configure(relief="raised", bg="#f0f0f0")

    def _process_channel(self, samples, ch_name):
        flt = self.channel_filters[ch_name]
        if flt is None:
            return samples
        b, a, zi = flt
        out, zi_next = lfilter(b, a, samples, zi=zi)
        self.channel_filters[ch_name] = (b, a, zi_next)
        return out.astype(np.float32)

    def _apply_delay(self, chunk, delay_ms, buf):
        target_len = int((delay_ms / 1000.0) * SAMPLE_RATE)
        if len(buf) != target_len:
            buf = np.zeros((target_len, 2), dtype=np.float32)
        if target_len == 0:
            return chunk, buf
        combined = np.vstack((buf, chunk))
        out = combined[: len(chunk)]
        new_buf = combined[len(chunk) :]
        return out, new_buf

    def _input_callback(self, indata, frames, time_info, status):
        if not self.running:
            return
        with self.lock:
            ch_data = {}
            for i, name in enumerate(CHANNELS):
                raw = indata[:, i] if i < indata.shape[1] else np.zeros(frames, dtype=np.float32)
                ch_data[name] = self._process_channel(raw, name)

            bt1_l = (ch_data["FL"] + ch_data["SL"]) * 0.65
            bt1_r = (ch_data["FR"] + ch_data["SR"]) * 0.65
            bt1_stereo = np.clip(np.column_stack((bt1_l, bt1_r)), -1.0, 1.0)

            bt2_l = ch_data["Center"] * 0.85
            bt2_r = ch_data["Subwoofer"] * 0.95
            bt2_stereo = np.clip(np.column_stack((bt2_l, bt2_r)), -1.0, 1.0)

            bt1_stereo, self.delay_buf_1 = self._apply_delay(bt1_stereo, self.bt1_delay_var.get(), self.delay_buf_1)
            bt2_stereo, self.delay_buf_2 = self._apply_delay(bt2_stereo, self.bt2_delay_var.get(), self.delay_buf_2)

        try:
            self.q_bt1.put_nowait(bt1_stereo)
            self.q_bt2.put_nowait(bt2_stereo)
        except queue.Full:
            pass

    def _output_worker(self, dev_id, q):
        try:
            with sd.OutputStream(
                device=dev_id, samplerate=SAMPLE_RATE, channels=2, dtype="float32", blocksize=BLOCK_SIZE
            ) as stream:
                while self.running:
                    try:
                        data = q.get(timeout=0.2)
                        stream.write(data)
                    except queue.Empty:
                        continue
        except Exception as exc:
            self.root.after(0, lambda: self.status_lbl.configure(text=f"Output error: {exc}"))

    def _audio_loop(self):
        in_idx = self.in_devices[self.in_combo.current()][0]
        bt1_idx = self.out_devices[self.bt1_combo.current()][0]
        bt2_idx = self.out_devices[self.bt2_combo.current()][0]

        t1 = threading.Thread(target=self._output_worker, args=(bt1_idx, self.q_bt1), daemon=True)
        t2 = threading.Thread(target=self._output_worker, args=(bt2_idx, self.q_bt2), daemon=True)
        t1.start()
        t2.start()

        try:
            with sd.InputStream(
                device=in_idx,
                samplerate=SAMPLE_RATE,
                channels=6,
                dtype="float32",
                blocksize=BLOCK_SIZE,
                callback=self._input_callback,
            ):
                while self.running:
                    sd.sleep(100)
        except Exception as exc:
            self.root.after(0, lambda: self.status_lbl.configure(text=f"Input error: {exc}"))
            self.root.after(0, self.stop)

    def start(self):
        if self.running or not self.in_devices or not self.out_devices:
            return
        self.running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_lbl.configure(text="Status: Running")
        threading.Thread(target=self._audio_loop, daemon=True).start()

    def stop(self):
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_lbl.configure(text="Status: Stopped")


if __name__ == "__main__":
    root = tk.Tk()
    app = BT51SplitterApp(root)
    root.mainloop()
