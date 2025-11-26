from manim import *
import numpy as np
from scipy.io import wavfile

# -----------------------------------------------------
# Load WAV and extract amplitude envelope
# -----------------------------------------------------
rate, data = wavfile.read("1.wav")

# If stereo, convert to mono
if len(data.shape) > 1:
    data = data.mean(axis=1)

# Normalize audio
data = data / np.max(np.abs(data))

# Downsample (Manim runs ~60fps)
target_fps = 60
samples_per_frame = int(rate / target_fps)

audio_envelope = []
for i in range(0, len(data), samples_per_frame):
    audio_envelope.append(np.abs(data[i:i+samples_per_frame]).mean())

# Extend envelope so animation doesn't crash early
audio_envelope = audio_envelope + [0]*2000


# -----------------------------------------------------
# Main Scene
# -----------------------------------------------------
class AudioReactiveSphere(Scene):
    def construct(self):
        # Base circle
        circle = Circle(radius=1.7, color=BLUE_A, stroke_width=4)
        fill_circle = Circle(radius=1.7, fill_color="#4db3ff", fill_opacity=0.4, stroke_width=0)

        self.add(fill_circle, circle)

        # Animation time index
        t = 0

        def update_sphere(mobj, dt):
            nonlocal t
            t += dt
            
            # Get audio amplitude for this frame
            idx = int(t * target_fps)
            amp = audio_envelope[idx] if idx < len(audio_envelope) else 0

            # -----------------------------------------------------
            # Pulse effect: radius expands with amplitude
            # -----------------------------------------------------
            pulse = 1 + amp * 0.7
            fill_circle.scale(pulse, about_point=ORIGIN)
            circle.scale(pulse, about_point=ORIGIN)

            # -----------------------------------------------------
            # Random drifting movement (audio-modulated)
            # -----------------------------------------------------
            drift_strength = amp * 0.25
            dx = (np.random.random() - 0.5) * drift_strength
            dy = (np.random.random() - 0.5) * drift_strength
            shift_vec = np.array([dx, dy, 0])
            fill_circle.shift(shift_vec)
            circle.shift(shift_vec)

            # -----------------------------------------------------
            # Wavy outline deformation
            # -----------------------------------------------------
            freq = 6 + amp * 20
            wave_amp = 0.05 + amp * 0.2

            new_points = []
            for p in circle.get_points():
                x, y, z = p
                angle = np.arctan2(y, x)
                r = 1.7 * pulse + np.sin(angle * freq + t * 3) * wave_amp
                new_x = r * np.cos(angle)
                new_y = r * np.sin(angle)
                new_points.append([new_x, new_y, 0])

            circle.set_points_as_corners(new_points)

        # Attach updater
        circle.add_updater(update_sphere)

        # Duration: same as audio length
        total_time = len(data) / rate
        self.wait(total_time)

        circle.remove_updater(update_sphere)
