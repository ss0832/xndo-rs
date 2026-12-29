# Scope

Version 1.0.0 provides molecular, non-periodic calculations for the native
methods listed in `README.md`. Every native ground-state engine exposes an
analytic gradient and Hessian with RHF/UHF references, orbital energies with the
HOMO/LUMO pair, and Molden wavefunction output. ZINDO/S, for main-group
elements and transition metals alike, adds
spin-adapted singlet/triplet RHF-CIS and spin-orbital UCIS properties,
excitation derivatives, and absolute-state derivatives.

`docs/limitations.md` states the known limitations of this release, with
workarounds. `docs/v0.3.0-delivery.md` is the historical record of 0.3.0.

Unsupported methods fail explicitly. Values from a related method are never
silently substituted.

Open-shell diatomics, including OH, retain UHF energies, analytic gradients
and Hessians (of the UHF solution reached, which for a degenerate state is
one symmetry-broken component), and vertical UCIS spectra. Their ZINDO/S
state-specific UCIS derivatives are not unique on a degenerate electronic
surface unless a state-averaged or diabatic model is selected; xndo-rs
therefore rejects those derivative requests explicitly.
Requested CIS/UCIS roots closer than 0.0001 eV are treated the same way:
vertical properties are retained, but a branch-dependent state derivative is
not returned as if it were unique.
