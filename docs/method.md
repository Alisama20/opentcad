# The method

## Equations

The unknowns are the potential $\psi$, the electrons $n$ and the holes $p$. In a steady state they follow

$$\nabla\cdot(\varepsilon\nabla\psi) = -q\,(p - n + N), \qquad \nabla\cdot\mathbf J_n = qR, \qquad \nabla\cdot\mathbf J_p = -qR,$$

where $N$ is the doping, positive for donors, and $R$ the pairs that disappear in each cm³ and second. The carriers move because of the field and because they spread:

$$\mathbf J_n = -q\mu_n n\nabla\phi_n, \qquad n = n_i\,e^{(\psi-\phi_n)/V_T}, \qquad V_T = \frac{kT}{q},$$

and the same for the holes with the opposite signs. The zero of $\psi$ is silicon without doping and without voltage.

## Grid

The grid has lines in x and y. Each node has a box around it, which goes to the middle of its neighbours. The equations are integrals over these boxes, so what leaves a box enters the next one, and no current is lost.

The materials, the doping and the mobility belong to the cells between the lines. An edge of a device is then exactly at a line.

Between two nodes at a distance $h$, the current for each unit of area is the exact solution for a constant field (Scharfetter and Gummel, 1969):

$$J_n = \frac{q\mu_n V_T}{h}\left[n_2\,B\left(u\right) - n_1\,B\left(-u\right)\right], \qquad u = \frac{\psi_2-\psi_1}{V_T} + \ln\frac{n_{i2}}{n_{i1}}, \qquad B(u) = \frac{u}{e^u-1}.$$

It does not oscillate when the potential changes much more than $V_T$ in one cell.

## Contacts

- On silicon, the carriers have the values of equilibrium without a net charge, and $\psi$ is the one of this doping plus the voltage.
- On an insulator, $\psi = V - (W - \chi_m)$, where $W$ is the work function of the metal and $\chi_m$ the energy from the vacuum to the middle of the gap, with the small correction of the densities of states.
- The other borders reflect everything.

The current of a contact is the sum of what arrives to its nodes.

## Silicon

**Gap.** $E_g = 1.17 - 4.73\times10^{-4}\,T^2/(T+636)$ eV, and densities of states of $2.86\times10^{19}$ and $3.10\times10^{19}$ cm⁻³ at 300 K [Green, 1990]. This gives $n_i = 1.08\times10^{10}$ cm⁻³. The doping makes it narrower by

$$\Delta E_g = 9\ \text{meV}\left(L + \sqrt{L^2 + 0.5}\right), \qquad L = \ln\frac{N}{10^{17}\ \text{cm}^{-3}}.$$

**Mobility.** The first part is the one of the crystal with impurities [Masetti, 1983]. At the surface, the vibrations and the roughness add their effects [Lombardi, 1988]:

$$\frac1\mu = \frac{1}{\mu_{\text{impurities}}} + e^{-d/10\,\text{nm}}\left(\frac{1}{\mu_{\text{vibrations}}(E_\perp)} + \frac{1}{\mu_{\text{roughness}}(E_\perp)}\right),$$

where $d$ is the distance to the oxide and $E_\perp$ the vertical field. The exponential turns off the effect far from the oxide. Then the velocity has a limit [Canali, 1975]:

$$\mu(F) = \frac{\mu}{\left[1 + (\mu F/v)^\beta\right]^{1/\beta}}, \qquad F = |\nabla\phi|.$$

**Recombination** in defects at the middle of the gap [Shockley, Read and Hall, 1952]:

$$R = \frac{np - n_i^2}{\tau_p(n+n_i) + \tau_n(p+n_i)}, \qquad \tau = \frac{\tau_0}{1 + N/10^{16}\ \text{cm}^{-3}}.$$

The values of $\tau_0$, 10 and 3 µs, are only typical ones. They depend on how clean the silicon is.

## Solution

1. **Equilibrium.** Without voltages in the silicon there is only one unknown, $\psi$. The gates already have their voltages. The method of Newton solves it, with steps that grow only as a logarithm when they are larger than $V_T$.
2. **Voltages.** They grow in steps of at most `step`, and each solution is the start of the next one. If two steps go in the same direction, the start is a line through the last two solutions. If a step fails, it becomes half as large.
3. **All the equations together.** The method of Newton solves $\psi$, $n$ and $p$ at the same time. The first iterations keep the mobility constant, because its derivatives send a distant start in a bad direction. The last ones have all the derivatives, and the number of correct digits doubles in each one.

The derivatives do not come from formulas by hand. Each number carries its derivatives with respect to the eight values of its cell, and the operations propagate them. For this reason `mobility` can be a new function without more work.

The linear systems have three unknowns for each node. SuperLU solves them, in the order of nested dissection (George, 1973): first both halves of the grid, and then the line between them. It takes a third of the time of the usual order.

## Numbers of a transistor

- `threshold`: the tangent of the curve at its largest slope crosses zero at this voltage. With `at`, the voltage for a given current.
- `swing`: the smallest $dV/d\log_{10}I$. In a perfect transistor it is $V_T\ln 10$, 59.5 mV at 300 K.
