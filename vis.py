"""
audio_ring_visualizer_filled.py
Real-time filled circular "liquid waves" audio visualizer using PyOpenGL + Pygame + sounddevice

Requirements:
  pip install numpy soundfile sounddevice pygame PyOpenGL pyrr

Run:
  python audio_ring_visualizer_filled.py
"""

import sys
import math
from collections import deque

import numpy as np
import soundfile as sf
import sounddevice as sd
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# ---------- User settings ----------
AUDIO_FILE = "1.wav"   # path to your wav (mono or stereo)
FPS = 60               # render FPS
NUM_VERTS = 512        # vertices around the circumference (per ring)
RADIUS = 6.0           # base radius
MAG_STRENGTH = 6.0     # how much the waves displace
SMOOTHING = 0.85       # smoothing for displayed spectrum (0..1)
NUM_RINGS = 36         # concentric rings to give a "filled" look
WINDOW_BLOCK = 2048    # FFT block size (power of two preferred)
# -----------------------------------

# Shared queue for audio FFT magnitudes
spectrum_deque = deque(maxlen=1)

def audio_callback_factory(data, samplerate, blocksize=WINDOW_BLOCK):
    """
    Returns a callback function for sounddevice.OutputStream.
    Reads frames from 'data' and computes FFT magnitudes put into spectrum_deque.
    """
    num_samples = data.shape[0]
    channels = 1 if data.ndim == 1 else data.shape[1]
    read_ptr = 0

    # pre-window for FFT
    window = np.hanning(blocksize)

    def callback(outdata, frames, time, status):
        nonlocal read_ptr
        if status.output_underflow:
            outdata.fill(0)
            return

        # grab chunk, wrap-around if needed
        end = read_ptr + frames
        if end <= num_samples:
            chunk = data[read_ptr:end]
            read_ptr = end % num_samples
        else:
            part1 = data[read_ptr:num_samples]
            part2 = data[0:end - num_samples]
            chunk = np.concatenate((part1, part2), axis=0)
            read_ptr = end - num_samples

        # ensure stereo output shape (frames, channels)
        if channels == 1:
            outdata[:] = np.expand_dims(chunk, axis=1)
            mono = chunk
        else:
            outdata[:] = chunk
            mono = np.mean(chunk, axis=1)

        # if shorter than window, pad
        if len(mono) < blocksize:
            mono = np.pad(mono, (0, blocksize - len(mono)))

        # windowed FFT
        windowed = mono[:blocksize] * window
        fft = np.fft.rfft(windowed)
        mags = np.abs(fft)

        # avoid divide by zero and normalize to 0..1
        mags = mags / (np.max(mags) + 1e-9)

        # reduce to NUM_VERTS bins (pick indices evenly across spectrum)
        if len(mags) >= NUM_VERTS:
            bins = np.linspace(0, len(mags) - 1, NUM_VERTS, dtype=int)
            binned = mags[bins]
        else:
            # less freq bins than NUM_VERTS: interpolate
            x_old = np.linspace(0, 1, len(mags))
            x_new = np.linspace(0, 1, NUM_VERTS)
            binned = np.interp(x_new, x_old, mags)

        # smooth with previous frame
        last = spectrum_deque[0] if len(spectrum_deque) else None
        if last is None:
            spectrum_deque.append(binned)
        else:
            sm = SMOOTHING * last + (1.0 - SMOOTHING) * binned
            spectrum_deque.append(sm)

    return callback

def start_audio_thread(wav_path):
    data, sr = sf.read(wav_path, dtype='float32')
    # ensure shape (frames, channels)
    if data.ndim == 1:
        data_out = data.reshape(-1, 1)
    else:
        data_out = data

    blocksize = WINDOW_BLOCK
    callback = audio_callback_factory(data_out, sr, blocksize=blocksize)
    stream = sd.OutputStream(samplerate=sr, channels=data_out.shape[1], callback=callback, blocksize=blocksize)
    stream.start()
    return stream

def init_pygame(width=1200, height=800):
    pygame.init()
    pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Filled Liquid Circle Audio Visualizer")
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glPointSize(3.0)
    glEnable(GL_POINT_SMOOTH)
    glShadeModel(GL_SMOOTH)

def setup_camera(width, height):
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45.0, (width / float(height)), 0.1, 200.0)
    glMatrixMode(GL_MODELVIEW)

def render_loop():
    width, height = pygame.display.get_surface().get_size()
    setup_camera(width, height)

    # Precompute angles for circumference
    angles = np.linspace(0.0, 2.0 * math.pi, NUM_VERTS, endpoint=False)
    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    clock = pygame.time.Clock()
    rot_angle = 0.0

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == QUIT:
                running = False
            elif ev.type == KEYDOWN:
                if ev.key == K_ESCAPE:
                    running = False

        glClearColor(0.02, 0.02, 0.03, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        # camera transform
        glTranslatef(0.0, -2.0, -30.0)
        rot_angle += 0.35
        glRotatef(12, 1, 0, 0)
        glRotatef(rot_angle, 0, 1, 0)

        # get latest spectrum (or zeros)
        if len(spectrum_deque):
            spectrum = spectrum_deque[-1]
        else:
            spectrum = np.zeros(NUM_VERTS, dtype=float)

        # compute beat / boom factor
        avg_amp = float(np.mean(spectrum))
        boom = 1.0 + avg_amp * 2.8    # adjust multiplier for stronger pulses

        # dynamic color based on beat (soft pulse)
        brightness = 0.45 + avg_amp * 0.55
        base_r = 0.06 * brightness
        base_g = 0.45 * brightness
        base_b = 0.95 * brightness

        # DRAW: many slightly translucent triangle-fans (concentric) to create filled liquid appearance
        # inner rings get stronger displacement -> gives sense of waves inside the filled circle
        for ring_idx in range(NUM_RINGS, 0, -1):
            t = ring_idx / float(NUM_RINGS)  # 0..1 (inner->outer)
            # choose alpha so inner rings stronger (slightly more opaque)
            alpha = 0.12 + (1.0 - t) * 0.45

            # color with slight variation per ring
            glColor4f(base_r * (0.9 + 0.2 * t), base_g * (0.9 + 0.15 * t), base_b * (0.9 + 0.1 * t), alpha)

            # base radius for this ring
            ring_base_r = RADIUS * (t * boom)

            glBegin(GL_TRIANGLE_FAN)
            # center vertex slightly offset by a subtle vertical bob
            center_y = math.sin(pygame.time.get_ticks() * 0.0006 + ring_idx * 0.05) * (avg_amp * 0.08)
            glVertex3f(0.0, center_y, 0.0)

            # perimeter vertices
            for i in range(NUM_VERTS + 1):  # +1 to close the fan cleanly
                idx = i % NUM_VERTS
                # wave contribution from spectrum: inner rings get larger multiplier
                wave_strength = spectrum[idx] * MAG_STRENGTH * (1.0 - t) * (1.4)
                r = ring_base_r + wave_strength

                x = cos_angles[idx] * r
                z = sin_angles[idx] * r
                y = spectrum[idx] * (MAG_STRENGTH * 0.35) * (1.0 - t)  # small vertical wiggle

                glVertex3f(x, y, z)
            glEnd()

        # RIM: bright outline with additive blending for glow
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)  # additive for glow
        glLineWidth(2.2)
        glColor4f(1.0, 0.95, 0.35, 0.9)
        glBegin(GL_LINE_LOOP)
        for i in range(NUM_VERTS):
            r = RADIUS * boom + spectrum[i] * (MAG_STRENGTH * 0.9)
            x = cos_angles[i] * r
            z = sin_angles[i] * r
            y = spectrum[i] * (MAG_STRENGTH * 0.45)
            glVertex3f(x, y, z)
        glEnd()

        # thin soft rim (slightly larger) for halo
        glLineWidth(1.0)
        glColor4f(0.3, 0.7, 1.0, 0.16)
        glBegin(GL_LINE_LOOP)
        for i in range(0, NUM_VERTS, max(1, NUM_VERTS // 256)):
            r = RADIUS * boom * 1.06 + spectrum[i] * (MAG_STRENGTH * 0.25)
            x = cos_angles[i] * r
            z = sin_angles[i] * r
            y = spectrum[i] * (MAG_STRENGTH * 0.12)
            glVertex3f(x, y, z)
        glEnd()

        # optional central sparkle points
        glPointSize(2.0)
        glColor4f(1.0, 0.98, 0.8, 0.75)
        glBegin(GL_POINTS)
        step = max(1, NUM_VERTS // 128)
        for i in range(0, NUM_VERTS, step):
            r = (RADIUS * 0.12) * (0.6 + 0.4 * math.sin(pygame.time.get_ticks() * 0.001 + i))
            x = cos_angles[i] * r * 0.2
            z = sin_angles[i] * r * 0.2
            y = (avg_amp * 0.15) * (1.0 + 0.5 * math.cos(i * 0.1))
            glVertex3f(x, y, z)
        glEnd()

        # restore blend func to standard
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit(0)

def main():
    # check audio file
    try:
        _ = sf.info(AUDIO_FILE)
    except Exception as e:
        print(f"Error reading audio file {AUDIO_FILE}: {e}")
        print("Please provide a valid WAV file path in AUDIO_FILE variable")
        return

    # start audio stream
    try:
        stream = start_audio_thread(AUDIO_FILE)
    except Exception as e:
        print("Failed to start audio output stream:", e)
        return

    # init display and run
    init_pygame(1200, 800)
    try:
        render_loop()
    finally:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
