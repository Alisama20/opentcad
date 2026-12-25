# The method

## Equations

The unknowns are the potential $\psi$, the electrons $n$ and the holes $p$. In a steady state they follow

```math
\nabla\cdot(\varepsilon\nabla\psi) = -q\,(p - n + N), \qquad \nabla\cdot\mathbf J_n = qR, \qquad \nabla\cdot\mathbf J_p = -qR,
```

where $N$ is the doping, positive for donors, and $R$ the pairs that disappear in each cm³ and second. The carriers move because of the field and because they spread:

```math
\mathbf J_n = -q\mu_n n\nabla\phi_n, \qquad n = n_i\,e^{(\psi-\phi_n)/V_T}, \qquad V_T = \frac{kT}{q},
```

and the same for the holes with the opposite signs. The zero of $\psi$ is silicon without doping and without voltage.

## Grid

The grid has lines in x and y. Each node has a box around it, which goes to the middle of its neighbours. The equations are integrals over these boxes, so what leaves a box enters the next one, and no current is lost.

The materials, the doping and the mobility belong to the cells between the lines. An edge of a device is then exactly at a line.

Between two nodes at a distance $h$, the current for each unit of area is the exact solution for a constant field (Scharfetter and Gummel, 1969):

```math
J_n = \frac{q\mu_n V_T}{h}\left[n_2\,B\left(u\right) - n_1\,B\left(-u\right)\right], \qquad u = \frac{\psi_2-\psi_1}{V_T} + \ln\frac{n_{i2}}{n_{i1}}, \qquad B(u) = \frac{u}{e^u-1}.
```

It does not oscillate when the potential changes much more than $V_T$ in one cell.

## Contacts

- On silicon, the carriers have the values of equilibrium without a net charge, and $\psi$ is the one of this doping plus the voltage.
- On an insulator, $\psi = V - (W - \chi_m)$, where $W$ is the work function of the metal and $\chi_m$ the energy from the vacuum to the middle of the gap, with the small correction of the densities of states.
- The other borders reflect everything.

The current of a contact is the sum of what arrives to its nodes.

## Silicon

**Gap.** $`E_g = 1.17 - 4.73\times10^{-4}\,T^2/(T+636)`$ eV, and densities of states of $2.86\times10^{19}$ and $3.10\times10^{19}$ cm⁻³ at 300 K [Green, 1990]. This gives $n_i = 1.08\times10^{10}$ cm⁻³. The doping makes it narrower by

$$\Delta E_g = 9\ \text{meV}\left(L + \sqrt{L^2 + 0.5}\right), \qquad L = \ln\frac{N}{10^{17}\ \text{cm}^{-3}}.$$

**Mobility.** The first part is the one of the crystal with impurities [Masetti, 1983]. At the surface, the vibrations and the roughness add their effects [Lombardi, 1988]:

```math
\frac1\mu = \frac{1}{\mu_{\text{impurities}}} + e^{-d/10\,\text{nm}}\left(\frac{1}{\mu_{\text{vibrations}}(E_\perp)} + \frac{1}{\mu_{\text{roughness}}(E_\perp)}\right),
```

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

## Time

With time, the charge of each box changes:

$$\nabla\cdot\mathbf J_n = q\left(R + \frac{\partial n}{\partial t}\right), \qquad \nabla\cdot\mathbf J_p = -q\left(R + \frac{\partial p}{\partial t}\right).$$

The derivative uses the last two points (Gear, 1971). With $h$ the step and $r$ its ratio to the one before,

```math
\frac{\partial n}{\partial t} \approx \frac1h\left[\frac{1+2r}{1+r}\,n_{k+1} - (1+r)\,n_k + \frac{r^2}{1+r}\,n_{k-1}\right].
```

After a corner of a voltage it begins again with the formula of Euler, which needs only one point.

**Steps.** A parabola through the last three points guesses the next one. The distance between the guess and the solution gives the error of the step, and the next step is as long as the `tolerance` allows. For the carriers the error is the change of their part of the charge at each place, in units of $V_T$.

**Current of a contact.** It is the one of the carriers and the change of the charge of the metal, which is what is left of the equation of the potential at its nodes. The sum of the currents of all the contacts is then zero at each step, up to rounding.

**Densities below zero.** The formula with two points can give a density a little below zero where there are almost no carriers. It stays like that, because to put zero there would create charge.

## Small waves

At a frequency $\omega$ each unknown changes as $e^{i\omega t}$, so $\partial/\partial t$ is only $i\omega$. The matrix is the last one of the method of Newton with these new terms, and one linear system gives the current of each contact for one volt at each one. There is no small step to choose.

## Noise

Each random event adds a few carriers to the equation of a node, or takes them. The question is how much the current of a contact changes then. With $F(u)=0$ the equations, $J$ their matrix and $I(u)$ the current, one transposed system answers it for all the nodes at the same time [Shockley, Copeland and James, 1966]:

$$J^{\mathsf T}\lambda = -\frac{\partial I}{\partial u}, \qquad \delta I = \lambda\cdot\delta F.$$

The noise is then a sum over the places where something happens, because they are independent:

- **Movement of the carriers.** Each side between two boxes is a small resistor. Its noise is $4kT$ times the current that crosses it over the difference of the quasi-Fermi levels, and its effect is $(\lambda_2-\lambda_1)^2$. In equilibrium the sum is $4kTG$, as Nyquist says, also in the discrete equations.
- **Pairs in the defects.** Each one that appears or disappears is an event, and it changes both $\lambda_n$ and $\lambda_p$.
- **Traps of the insulator** [McWhorter, 1957]. The electrons go in and out of them by tunneling, and each depth has its own time. For an area $A$ of the surface the number of full traps has a noise

  ```math
  S_N = \frac{A\,N_T\,kT}{\gamma f},
  ```

  with $N_T$ the traps in each cm³ and eV and $\gamma$ the `decay` of the wave of an electron. A full trap is one electron more in the equation of the potential at the surface. With `scattering`, it also slows the carriers at less than 10 nm down: $`\delta\ln\mu = -\alpha\mu\,\delta Q`$ [Ghibaudo et al., 1991].
- **Mobility** [Hooge, 1969]. In each cell with $N$ carriers $S_{\ln\mu} = \alpha_H/(fN)$.

The step of one electron, `Noise.step`, is the part of $\lambda$ of the potential. It has no approximation other than a small change.

The noise is the one of a slow signal. Near the cut-off frequency of the device the charges need time to follow, and the white noise changes.

## Circuits

The voltage of a node is one more unknown, and its equation says that the currents that leave it add to zero. In each iteration, the unknowns inside of a device are

```math
\delta u = \delta u_0 + \sum_c \frac{\partial u}{\partial V_c}\,\delta V_c,
```

where $c$ are its contacts. The factors of the matrix are the same for all these terms. Each device then gives to the circuit its current and a small matrix of conductances, as a resistor does. The circuit finds $\delta V$, and the devices their $\delta u$. It is the method of Newton for everything together, and not a loop between the devices and the circuit. The devices are solved at the same time in different threads.

## Numbers of a transistor

- `threshold`: the tangent of the curve at its largest slope crosses zero at this voltage. With `at`, the voltage for a given current.
- `swing`: the smallest $dV/d\log_{10}I$. In a perfect transistor it is $V_T\ln 10$, 59.5 mV at 300 K.
