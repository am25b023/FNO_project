import os
import numpy as np
import wave

# ==============================================================================
# 1. SETUP & DATA LOADING
# ==============================================================================
path1 = r'C:\Users\itsni\Desktop\FNO_project\Data\...'
x_dict = np.load(path1)

output_dir = "microstructure_12tone_mechanics_5s_microstructure_name"
os.makedirs(output_dir, exist_ok=True)

sample_idx = 0
# Shape: (256, 256) - 256 rows (Y-coords), 256 cols (X-coords)
material_sample = x_dict[sample_idx].astype(np.float32) 

# Audio Parameters
sample_rate = 8000
duration_sec = 5.0  # Time stretching single row across 5 seconds
total_samples = int(sample_rate * duration_sec) # 40,000 samples

# ==============================================================================
# 2. MECHANICAL PROPERTIES (E1/E2 STIFFNESS CONTRAST)
# ==============================================================================
E_matrix = 3.0       # E2 (Matrix Modulus, e.g., 3 GPa)
E_ratio = 10.0       # E1 / E2 stiffness contrast ratio
E_inclusion = E_matrix * E_ratio  # E1 (Inclusion Modulus = 30 GPa)

print(f"Mechanical Configuration:")
print(f" - Matrix (E2): {E_matrix} GPa")
print(f" - Inclusion (E1): {E_inclusion} GPa (Contrast Ratio E1/E2 = {E_ratio}:1)")

# Base Chromatic Scale Frequencies (C4 to B4 in Hz)
base_chromatic_freqs = np.array([
    261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 
    370.00, 392.00, 415.30, 440.00, 466.16, 493.88
])

print("\nProcessing 256 microstructure rows into 5-second chromatic audio tracks...")

# ==============================================================================
# 3. SPATIAL & MECHANICAL MAPPING PIPELINE
# ==============================================================================
for row_idx in range(256):  # Y-coordinate loop
    row_data = material_sample[row_idx, :]  # 256 X-coordinate pixels
    
    # --------------------------------------------------------------------------
    # A. Y-COORDINATE: Global Octave Register Shift
    # Shifting vertical position from low pitch (row 0) to higher pitch (row 255)
    # --------------------------------------------------------------------------
    octave_shift_factor = 0.8 + (row_idx / 256.0) * 0.4  # Scales from 0.8x to 1.2x
    current_chromatic_freqs = base_chromatic_freqs * octave_shift_factor

    # --------------------------------------------------------------------------
    # B. MECHANICAL FIELD: Map pixels to Young's Modulus (E)
    # --------------------------------------------------------------------------
    p_min, p_max = row_data.min(), row_data.max()
    if p_max - p_min > 1e-5:
        normalized_field = (row_data - p_min) / (p_max - p_min)
    else:
        normalized_field = np.zeros_like(row_data)
        
    local_E = E_matrix + normalized_field * (E_inclusion - E_matrix)

    # --------------------------------------------------------------------------
    # C. X-COORDINATE: Time Stretching 256 pixels across 5 seconds (40,000 samples)
    # --------------------------------------------------------------------------
    spatial_E_profile = np.interp(
        np.linspace(0, len(local_E) - 1, total_samples),
        np.arange(len(local_E)),
        local_E
    )

    # --------------------------------------------------------------------------
    # D. 12-TONE CHROMATIC QUANTIZATION (Indices 0 to 11)
    # --------------------------------------------------------------------------
    min_E, max_E = spatial_E_profile.min(), spatial_E_profile.max()
    if max_E - min_E > 1e-5:
        norm_E = (spatial_E_profile - min_E) / (max_E - min_E)
    else:
        norm_E = np.zeros_like(spatial_E_profile)
        
    note_indices = np.floor(norm_E * 12).astype(int)
    note_indices = np.clip(note_indices, 0, 11)

    # --------------------------------------------------------------------------
    # E. WAVEFORM SYNTHESIS
    # --------------------------------------------------------------------------
    instantaneous_freq = np.array([current_chromatic_freqs[idx] for idx in note_indices])
    phase = 2.0 * np.pi * np.cumsum(instantaneous_freq) / sample_rate
    audio_wave = np.sin(phase)

    # 50ms fade-in/fade-out envelope to prevent click artifacts
    fade_len = int(sample_rate * 0.05)
    envelope = np.ones_like(audio_wave)
    envelope[:fade_len] = np.linspace(0, 1, fade_len)
    envelope[-fade_len:] = np.linspace(1, 0, fade_len)
    audio_wave = audio_wave * envelope

    # Convert to 16-bit PCM integer bytes for Windows Media Player compatibility
    audio_int16 = (audio_wave * 32767).astype(np.int16)
    filename = os.path.join(output_dir, f"row_{row_idx:03d}.wav")

    with wave.open(filename, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())

print(f"\nCompleted! Generated 256 WAV files in: '{output_dir}'")
