import numpy as np
import matplotlib.pyplot as plt
import librosa

x, sr = librosa.load("audio_con_ruido.wav")
#x, sr = librosa.load("audio_sin_ruido.wav")

x_fft = np.fft.rfft(x)

fxs = np.fft.rfftfreq(len(x), 1/sr)

fig, axs = plt.subplots(2, 1, figsize=(10, 4))

axs[0].plot(fxs, np.abs(x_fft), 'r-')
axs[0].set_title('Espectro de frecuencias')
axs[0].set_xlim(0,1000)
axs[0].grid()
plt.tight_layout()
plt.show()