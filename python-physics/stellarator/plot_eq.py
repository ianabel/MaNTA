import matplotlib.pyplot as plt
import desc
from desc.plotting import plot_boozer_surface, plot_boundaries

eqs = desc.io.load("paper/eq9_all_equilibria.h5")

fig, axs = plt.subplots(1, len(eqs) + 1)
fig.set_figwidth(12)

for k in range(0, len(eqs)):
    plot_boozer_surface(eqs[k], rho=1.0, fieldlines=4, ax=axs[k])

plot_boundaries(eqs, ax=axs[-1])
plt.show()
