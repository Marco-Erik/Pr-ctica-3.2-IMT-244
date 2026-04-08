import numpy as np
import matplotlib.pyplot as plt
import librosa
import soundfile

x, sr = librosa.load("audio_con_ruido.wav")

x_fft = np.fft.rfft(x)
fxs = np.fft.rfftfreq(len(x), 1/sr)

y_fft = np.copy(x_fft)
y_fft[fxs > 520] = 0

soundfile.write("audio_filtrado.wav", np.fft.irfft(y_fft), sr)

fig, axs = plt.subplots(2, 1, figsize=(10, 4))

axs[0].plot(fxs, np.abs(x_fft), 'r-')
axs[0].set_title('Espectro de frecuencias')
axs[0].set_xlim(0,1000)
axs[0].grid()

axs[1].plot(fxs, np.abs(y_fft), 'b-')
axs[1].set_title('Espectro de frecuencias filtrado')
axs[1].set_xlim(0,1000)
axs[1].grid()

plt.tight_layout()
plt.show()