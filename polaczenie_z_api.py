import numpy as np
import matplotlib.pyplot as plt

def load_data(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # pomijanie pustych linii

            # Parsowanie jednej linii np.:
            # "(np.float64(369.08021087646483), 100), 0"
            try:
                # Zamieniamy "np.float64(...)" na float(...)
                line = line.replace('np.float64', 'float')

                # Oceniamy jako strukturę Pythona
                parsed = eval(line)

                data.append(parsed)
            except Exception as e:
                print(f"Nie udało się sparsować linii: {line} – {e}")

    return data

data = load_data("progress.txt")
print(data[0][0])
x = []
y = []
for i in range(len(data)):
    print(data[i][0])
    if data[i][0][1] == 0:
        pass
    else:
        y.append(data[i][0][0])
        x.append(data[i][0][1])

plt.plot(x, y)
plt.xlabel('training step')
plt.ylabel('loss')
plt.show()

z = []
for i in range(len(data)):
    z.append(data[i][1])

x = np.linspace(0, len(z), len(z))
plt.plot(x, z)
plt.xlabel('training step')
plt.ylabel('loss')
plt.show()

